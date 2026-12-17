//! The AVX-512 rows-in-lanes kernels (super-block and 16-row tail layouts, GFNI or VBMI decode)
//! agree with the scalar decode, and the fused layer agrees with gemv + epilogue, bit for bit,
//! for any shape, weights, activations and epilogue parameters. On a CPU without AVX-512 VNNI
//! this checks the scalar fallback against itself plus the epilogue.
#![no_main]
use libfuzzer_sys::fuzz_target;
use ternary_gemm::cpu_lanes::{gemv, layer, Epi, PackedLanes};
use ternary_gemm::mlp::Act;

fuzz_target!(|data: &[u8]| {
    if data.len() < 12 {
        return;
    }
    let (hdr, body) = data.split_at(12);
    // Up to 300 rows (4 super-blocks + tails) and K up to 600.
    let n = u16::from_le_bytes([hdr[0], hdr[1]]) as usize % 300 + 1;
    let k = u16::from_le_bytes([hdr[2], hdr[3]]) as usize % 600 + 1;
    let act = [Act::Identity, Act::Relu, Act::Relu2][hdr[4] as usize % 3];
    let s = f32::from_le_bytes([hdr[5], hdr[6], hdr[7], hdr[8]]);
    let sum_q = i16::from_le_bytes([hdr[9], hdr[10]]) as i32;
    let seed = hdr[11];
    if !s.is_finite() || s == 0.0 {
        return;
    }
    let byte = |i: usize| -> u8 {
        if body.is_empty() {
            seed.wrapping_mul(i as u8 | 1)
        } else {
            body[i % body.len()] ^ seed
        }
    };
    let w: Vec<i8> = (0..n * k).map(|i| (byte(i) % 3) as i8 - 1).collect();
    let p = PackedLanes::from_ternary(&w, n, k);
    let q: Vec<i8> = (0..p.q_len())
        .map(|i| if i < k { byte(i * 7 + 3) as i8 } else { -128 })
        .collect();

    let mut fast = vec![0i32; p.n_padded()];
    let mut slow = vec![0i32; p.n_padded()];
    gemv(&p, &q, &mut fast);
    p.gemv_scalar(&q, &mut slow);
    assert_eq!(fast, slow, "gemv {n}x{k}");
    for r in 0..n {
        let want: i32 = (0..k)
            .map(|c| (w[r * k + c] as i32 + 1) * q[c] as i32)
            .sum();
        assert_eq!(slow[r], want, "row {r} of {n}x{k}");
    }

    let scale: Vec<f32> = (0..n)
        .map(|i| (byte(i + 11) as f32 - 128.0) / 37.0)
        .collect();
    let bias: Vec<f32> = (0..n)
        .map(|i| (byte(i + 13) as f32 - 128.0) / 91.0)
        .collect();
    let e = Epi {
        sum_q,
        s,
        scale: &scale,
        bias: &bias,
        act,
    };
    let mut got = vec![0f32; n];
    let m = layer(&p, &q, e, &mut got, None);
    let mut want = vec![0f32; n];
    ternary_gemm::cpu_packed::epilogue(&slow, sum_q, s, &scale, &bias, act, &mut want);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&got), bits(&want), "layer {n}x{k} s={s} {act:?}");
    let want_max = want.iter().fold(0f32, |a, v| a.max(v.abs()));
    if want.iter().all(|v| !v.is_nan()) {
        assert_eq!(m.to_bits(), want_max.to_bits(), "max {n}x{k}");
    }
});
