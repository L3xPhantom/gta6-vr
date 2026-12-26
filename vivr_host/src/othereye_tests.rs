use super::*;

#[test]
fn the_constants_are_laid_out_as_in_the_shader() {
    // (HLSL starts a new row of four when a value would cross one.)
    assert_eq!(std::mem::offset_of!(Constants, shift), 40);
    assert_eq!(std::mem::offset_of!(Constants, old_camera), 48);
    assert_eq!(std::mem::offset_of!(Constants, extent), 96);
    assert_eq!(std::mem::offset_of!(Constants, bar), 108);
    assert_eq!(std::mem::offset_of!(Constants, full), 112);
    assert_eq!(size_of::<Constants>(), 128);
}

/// The passes on a Direct3D 12 device (Windows' own software one will do): a wall and, close to
/// the eyes, a board that moves by itself, before a head that moves and turns. The made eye's
/// picture is held against what that eye really sees.
#[cfg(windows)]
#[test]
fn the_made_eye_sees_what_it_should() {
    use crate::cam::Cam;
    use crate::depth::Depth;
    use crate::eyedlss::tests::{axes, camera, half, seen, SHAPE};
    use crate::render::tests::{download, run, upload};
    use windows::core::w;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::System::LibraryLoader::LoadLibraryW;

    // The picture, and the size the game draws at.
    const W: usize = 480;
    const H: usize = 420;
    const RW: usize = 320;
    const RH: usize = 280;
    const IPD: f64 = 0.063;
    const JITTER: [[f64; 2]; 2] = [[0.31, -0.22], [-0.37, 0.18]];

    // Time 0: the made eye's own last picture; time 1: the frame, of the other eye, and what is
    // to be made.
    let eye_at = |k: usize, eye: u32| -> Cam {
        let t = k as f64;
        let side = if eye == 1 { -IPD / 2.0 } else { IPD / 2.0 };
        let yaw = 0.008 * t;
        let mut c = camera(
            [
                0.006 * t + side * yaw.cos(),
                0.012 * t + side * yaw.sin(),
                1.7,
            ],
            yaw,
            -0.004 * t,
        );
        c.eye = eye;
        c
    };
    let board = |k: usize| [0.008 * k as f64, 0.0, 0.004 * k as f64];
    let tan = (99f64.to_radians() * 0.5).tan();
    // What is seen at a place of the picture (0 to 1): the point, and whether it is the board's.
    let hit = |k: usize, c: &Cam, at: [f64; 2]| -> ([f64; 3], bool) {
        let (a, o) = axes(c);
        let (u, v) = ((at[0] * 2.0 - 1.0) * tan * SHAPE, (1.0 - at[1] * 2.0) * tan);
        let ray: [f64; 3] = std::array::from_fn(|i| a[0][i] * u + a[1][i] + a[2][i] * v);
        let on = |far: f64| {
            let s = (far - o[1]) / ray[1];
            [o[0] + ray[0] * s, far, o[2] + ray[2] * s]
        };
        let (near, by) = (on(0.42), board(k));
        if (near[0] - by[0]).abs() < 0.1 && (near[2] - 1.66 - by[2]).abs() < 0.12 {
            (near, true)
        } else {
            (on(6.0), false)
        }
    };
    // The board is red and the wall blue, with waves to see things out of place by.
    let paint = |k: usize, (p, near): ([f64; 3], bool)| -> [f64; 3] {
        let wave = |a: f64| 0.5 + 0.25 * a.sin();
        if near {
            let b = board(k);
            [
                0.9,
                wave((p[0] - b[0]) * 120.0),
                wave((p[2] - b[2]) * 120.0),
            ]
        } else {
            [0.1, wave(p[0] * 7.0), wave(p[2] * 7.0)]
        }
    };
    let centre = |x: usize, y: usize, w: usize, h: usize, j: [f64; 2]| {
        [
            (x as f64 + 0.5 - j[0]) / w as f64,
            (y as f64 + 0.5 - j[1]) / h as f64,
        ]
    };
    let byte = |v: f64| (v * 255.0).round() as u8;
    let picture = |k: usize, c: &Cam| -> Vec<u8> {
        let mut out = Vec::new();
        for y in 0..H {
            for x in 0..W {
                // (Soft edges, as DLSS leaves them.)
                let mut sum = [0f64; 3];
                for i in 0..4 {
                    let part = [
                        f64::from(i & 1) * 0.5 - 0.25,
                        f64::from(i >> 1) * 0.5 - 0.25,
                    ];
                    let p = paint(k, hit(k, c, centre(x, y, W, H, part)));
                    (0..3).for_each(|n| sum[n] += p[n] / 4.0);
                }
                out.extend([byte(sum[0]), byte(sum[1]), byte(sum[2]), 0]);
            }
        }
        out
    };
    let depth_of = |k: usize, c: &Cam| -> Vec<u8> {
        let mut out = Vec::new();
        for y in 0..RH {
            for x in 0..RW {
                let h = hit(k, c, centre(x, y, RW, RH, JITTER[k]));
                out.extend((seen(c, h.0).1 as f32).to_le_bytes());
            }
        }
        out
    };
    // From the frame to the picture before it (the made eye's), in render pixels, in halves.
    let motion_of = |now: &Cam, then: &Cam| -> Vec<u8> {
        let mut out = Vec::new();
        for y in 0..RH {
            for x in 0..RW {
                let (p, near) = hit(1, now, centre(x, y, RW, RH, JITTER[1]));
                let (a, b) = (board(1), board(0));
                let old: [f64; 3] =
                    std::array::from_fn(|i| p[i] + if near { b[i] - a[i] } else { 0.0 });
                let (at, was) = (seen(now, p).0, seen(then, old).0);
                for (i, n) in [RW, RH].into_iter().enumerate() {
                    out.extend(half(((was[i] - at[i]) * n as f64 / 2.0) as f32).to_le_bytes());
                }
            }
        }
        out
    };

    // SAFETY: Direct3D 12 calls on objects made here.
    unsafe {
        LoadLibraryW(w!("d3d12.dll")).unwrap();
        let factory: windows::Win32::Graphics::Dxgi::IDXGIFactory4 =
            windows::Win32::Graphics::Dxgi::CreateDXGIFactory1().unwrap();
        let adapter: windows::Win32::Graphics::Dxgi::IDXGIAdapter =
            factory.EnumWarpAdapter().unwrap();
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).unwrap();
        let device = device.unwrap();
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
            .unwrap();
        let rgba = DXGI_FORMAT_R8G8B8A8_UNORM;
        let frame = |k: usize, c: &Cam, motion: Option<Vec<u8>>, stamp: u32| -> Frame {
            let small =
                |format, data: &[u8]| upload(&device, &queue, RW as u32, RH as u32, format, data);
            Frame {
                tex: upload(&device, &queue, W as u32, H as u32, rgba, &picture(k, c)),
                slot: 0,
                fence_value: 0,
                serial: 0,
                width: W as u32,
                height: H as u32,
                format: rgba,
                head_driven: true,
                pose_seq: 0,
                fov_deg: c.fov_deg,
                depth: Some(Depth {
                    tex: small(DXGI_FORMAT_R32_FLOAT, &depth_of(k, c)),
                    serial: 0,
                    size: (RW as u32, RH as u32),
                    used: (RW as u32, RH as u32),
                    made: std::time::Instant::now(),
                    motion: motion.map(|m| small(DXGI_FORMAT_R16G16_FLOAT, &m)),
                    jitter: JITTER[k].map(|j| j as f32),
                    mv_scale: [2.0, 2.0],
                    frame: None,
                }),
                ui: None,
                eye: c.eye as u8,
                stamp,
                cam: Some(*c),
                aspect: 0.0,
            }
        };
        // Both ways: the left eye's frame for the right eye, and the right one's for the left.
        for eye in [1u32, 2] {
            let (now, then, want) = (eye_at(1, eye), eye_at(0, 3 - eye), eye_at(1, 3 - eye));
            let fresh = frame(1, &now, Some(motion_of(&now, &then)), 8);
            let old = frame(0, &then, None, 7);
            let older = frame(0, &then, None, 5);
            let truth = picture(1, &want);
            let judge = |fresh: &Frame, old: Option<&Frame>| {
                let mut own = OtherEye::default();
                let mut made = None;
                run(&device, &queue, |list| {
                    made = own.record(&device, list, fresh, old, 0.0, IPD as f32);
                });
                let made = made.expect("a picture");
                // The same frame again: nothing is recorded, the same picture.
                run(&device, &queue, |list| {
                    let again = own.record(&device, list, fresh, old, 0.0, IPD as f32);
                    assert_eq!(again.unwrap().tex.as_raw(), made.tex.as_raw());
                });
                let out = download(&device, &queue, &made.tex, READABLE);
                let (mut wrong, mut hidden, mut hidden_wrong, mut ghosts) = (0, 0, 0, 0);
                for y in 0..H {
                    for x in 0..W {
                        let i = (y * W + x) * 4;
                        let off = (0..3).map(|n| out[i + n].abs_diff(truth[i + n])).max();
                        let off = off.unwrap() > 40;
                        wrong += usize::from(off);
                        // The wall, where the board was before it for the frame's eye.
                        let h = hit(1, &want, centre(x, y, W, H, [0.0; 2]));
                        let from = seen(&now, h.0).0;
                        let inside = from.iter().all(|v| (0.0..1.0).contains(v));
                        if !h.1 && inside && hit(1, &now, from).1 {
                            hidden += 1;
                            hidden_wrong += usize::from(off);
                        }
                        // The board's red well inside the wall: a piece of it repeated.
                        let wall_around = [-4i32, 4].iter().all(|d| {
                            let beside = |a: usize, b: i32, n: usize| {
                                (a as i32 + b).clamp(0, n as i32 - 1) as usize
                            };
                            !hit(1, &want, centre(beside(x, *d, W), y, W, H, [0.0; 2])).1
                                && !hit(1, &want, centre(x, beside(y, *d, H), W, H, [0.0; 2])).1
                        });
                        ghosts += usize::from(!h.1 && wall_around && out[i] > 128);
                    }
                }
                println!("eye {eye}: {wrong} of {} wrong; hidden wall {hidden}, {hidden_wrong} of it wrong; {ghosts} repeated", W * H);
                assert!(hidden > 2000, "the scene hides too little");
                (wrong, hidden, hidden_wrong, ghosts)
            };
            let (wrong, hidden, hidden_wrong, ghosts) = judge(&fresh, Some(&old));
            assert_eq!(ghosts, 0);
            assert!(wrong * 100 < W * H, "{wrong} pixels wrong");
            assert!(hidden_wrong * 20 < hidden, "{hidden_wrong} of {hidden}");
            // The offset inside the pixel is taken the right way round.
            let turned = |f: &Frame| {
                let mut f = f.clone();
                if let Some(d) = f.depth.as_mut() {
                    d.jitter = d.jitter.map(|j| -j);
                }
                f
            };
            let (other_way, ..) = judge(&turned(&fresh), Some(&turned(&old)));
            assert!(
                wrong < other_way,
                "{wrong}, the other way round {other_way}"
            );
            // A last picture from before the motion: the cameras say where things were.
            let (_, _, hidden_wrong, ghosts) = judge(&fresh, Some(&older));
            assert_eq!(ghosts, 0);
            assert!(hidden_wrong * 10 < hidden, "{hidden_wrong} of {hidden}");
            // None: something plausible, and no piece of the board.
            assert_eq!(judge(&fresh, None).3, 0);
        }
    }
}
