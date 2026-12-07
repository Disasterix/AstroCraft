use super::*;
use crate::astro_cmds::{DECONVOLUTION, INSTALL_DECONVOLUTION_MODEL, INSTALL_NOISE_MODEL, NOISE_REDUCTION};
use photocraft_geom::Rect;

/// A safetensors file of the training script's network with 2 channels and small pseudo-random
/// weights (the output layer's large enough that the network visibly changes an image).
fn model_bytes() -> Vec<u8> {
    let ch = [2usize, 4, 8, 16, 16];
    let mut shapes: Vec<(String, Vec<usize>)> = Vec::new();
    let mut conv = |name: String, shape: [usize; 4]| {
        shapes.push((format!("{name}.weight"), shape.to_vec()));
        shapes.push((format!("{name}.bias"), vec![if name.starts_with("up.") { shape[1] } else { shape[0] }]));
    };
    for i in 0..5 {
        conv(format!("enc.{i}.0"), [ch[i], if i == 0 { 1 } else { ch[i - 1] }, 3, 3]);
        conv(format!("enc.{i}.2"), [ch[i], ch[i], 3, 3]);
    }
    for (k, i) in (0..4).rev().enumerate() {
        conv(format!("up.{k}"), [ch[i + 1], ch[i], 2, 2]);
        conv(format!("dec.{k}.0"), [ch[i], ch[i] * 2, 3, 3]);
        conv(format!("dec.{k}.2"), [ch[i], ch[i], 3, 3]);
    }
    conv("out".into(), [1, ch[0], 1, 1]);
    let (mut header, mut data, mut seed) = (Vec::new(), Vec::<u8>::new(), 1u32);
    for (name, shape) in shapes {
        let scale = 2.0 / (shape.iter().skip(1).product::<usize>().max(1) as f32).sqrt();
        let start = data.len();
        for _ in 0..shape.iter().product::<usize>() {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            data.extend((((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * scale).to_le_bytes());
        }
        let dims: Vec<String> = shape.iter().map(usize::to_string).collect();
        header.push(format!(r#""{name}":{{"dtype":"F32","shape":[{}],"data_offsets":[{start},{}]}}"#, dims.join(","), data.len()));
    }
    let header = format!("{{{}}}", header.join(","));
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header.as_bytes());
    bytes.extend(data);
    bytes
}

/// A 32-bit RGB document whose pixel layer holds a noisy sky.
fn noisy_session() -> crate::Session {
    let mut s = crate::session();
    s.execute("file.new", json!({"width": 40, "height": 30, "depth": 32, "mode": "rgb"})).unwrap();
    s.execute("layer.new.layer", json!({})).unwrap();
    s.edit("sky", |doc, active| {
        let surf = doc.layer_mut(active.unwrap()).unwrap().surface_mut().unwrap();
        let mut seed = 9u32;
        for y in 0..30 {
            for x in 0..40 {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let v = 0.1 + 0.02 * ((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5);
                surf.fill_rect(Rect::new(x, y, x + 1, y + 1), &photocraft_raster::from_rgba(&surf.format(), [v, v, v, 1.0]));
            }
        }
        Ok(())
    })
    .unwrap();
    s
}

fn pixels(s: &crate::Session) -> Vec<[f32; 4]> {
    let d = s.active().unwrap();
    let surf = d.doc.layer(d.active_layer.unwrap()).unwrap().surface().unwrap();
    (0..30).flat_map(|y| (0..40).map(move |x| (x, y))).map(|(x, y)| surf.rgba(x, y)).collect()
}

/// One test, as the installed model is the process's: the learned method is refused (and the
/// image kept) until a model is installed, a file that isn't a model installs nothing, and an
/// installed model is copied into the Models folder, loaded and used. Each method has its own
/// model: the noise model doesn't make learned deconvolution run.
#[test]
fn the_learned_method_runs_the_installed_model_and_refuses_without_one() {
    let dir = std::env::temp_dir().join(format!("pc-learned-models-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    set_user_dir(Some(dir.join("Models")));
    let mut s = noisy_session();
    let before = pixels(&s);
    let refused = s.execute(NOISE_REDUCTION, json!({"method": "learned"})).unwrap_err().to_string();
    assert!(refused.contains("install"), "{refused}");
    assert_eq!(pixels(&s), before, "a refused run leaves the image");

    std::fs::create_dir_all(&dir).unwrap();
    let junk = dir.join("junk.safetensors");
    std::fs::write(&junk, b"not a model at all").unwrap();
    assert!(s.execute(INSTALL_NOISE_MODEL, json!({"path": junk.to_string_lossy()})).is_err());
    assert!(!dir.join("Models").join(file(ModelKind::NoiseReduction)).exists(), "nothing is installed from a bad file");

    let good = dir.join("mine.safetensors");
    std::fs::write(&good, model_bytes()).unwrap();
    let reply = s.execute(INSTALL_NOISE_MODEL, json!({"path": good.to_string_lossy()})).unwrap();
    assert_eq!(std::fs::read(dir.join("Models").join(file(ModelKind::NoiseReduction))).unwrap(), model_bytes(), "{reply}");
    assert!(reply["runsOn"].as_str().is_some_and(|r| !r.is_empty()), "{reply}");
    s.execute(NOISE_REDUCTION, json!({"method": "learned", "amount": 1})).unwrap();
    let after = pixels(&s);
    assert_ne!(after, before, "the learned method changed the image");
    assert!(after.iter().all(|p| p.iter().all(|v| v.is_finite())));

    let refused = s.execute(DECONVOLUTION, json!({"method": "learned"})).unwrap_err().to_string();
    assert!(refused.contains("installDeconvolutionModel"), "{refused}");
    assert_eq!(pixels(&s), after, "a refused run leaves the image");
    s.execute(INSTALL_DECONVOLUTION_MODEL, json!({"path": good.to_string_lossy()})).unwrap();
    assert!(dir.join("Models").join(file(ModelKind::Deconvolution)).is_file());
    s.execute(DECONVOLUTION, json!({"method": "learned", "protectBackground": false})).unwrap();
    assert_ne!(pixels(&s), after, "the learned deconvolution changed the image");
    set_user_dir(None);
    let _ = std::fs::remove_dir_all(&dir);
}
