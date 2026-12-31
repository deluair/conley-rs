use conley_core::binary_io::ConleyBinaryDataset;
use conley_core::distance::{
    haversine_km, wgs84_vincenty_km, DistanceMetric, NetworkGraph, SpatialKernel, TemporalKernel,
};
use conley_core::estimator::{fit_conley, ConleyConfig, ConleyInput};
use conley_core::hdfe::{absorb_hdfe, HdfeSpec};
use conley_core::inference::{
    compute_cluster_vcov, compute_driscoll_kraay_vcov, compute_hc_vcov,
    compute_twoway_cluster_vcov, spatial_block_ids, wild_cluster_bootstrap, CrvType, HcType,
    WildBootstrapConfig, WildWeight,
};
use conley_core::linalg::{invert_matrix, sandwich, solve_linear, xt_x, xt_y};
use conley_core::scpc::{compute_scpc, ScpcConfig};
use conley_core::spatial_index::BallTree;

type SampleData = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<i64>);

fn gen_sample(n: usize, seed: u64) -> SampleData {
    let mut s = seed;
    let mut next_u = || -> f64 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let k = 3;
    let mut x = vec![0.0; n * k];
    let mut y = vec![0.0; n];
    let mut lat = vec![0.0; n];
    let mut lon = vec![0.0; n];
    let mut time = vec![0i64; n];
    for i in 0..n {
        lat[i] = 22.0 + 4.0 * next_u();
        lon[i] = 88.0 + 4.0 * next_u();
        time[i] = (i % 5) as i64;
        let x1 = 2.0 * next_u() - 1.0;
        let x2 = 0.5 * x1 + 1.5 * (next_u() - 0.5);
        x[i * k] = 1.0;
        x[i * k + 1] = x1;
        x[i * k + 2] = x2;
        let eps = (next_u() - 0.5) * 0.8 + 0.3 * (lat[i] - 24.0);
        y[i] = 1.5 + 2.0 * x1 - 0.75 * x2 + eps;
    }
    (y, x, lat, lon, time)
}

#[test]
fn ball_tree_matches_brute_force_across_all_kernels_and_cutoffs() {
    let n = 120;
    let k = 3;
    let (y, x, lat, lon, time) = gen_sample(n, 123456789);
    let cutoffs = [50.0, 150.0, 300.0];

    for (metric, kernel) in [
        (
            DistanceMetric::Haversine { radius_km: 6371.0 },
            SpatialKernel::Bartlett,
        ),
        (
            DistanceMetric::Haversine { radius_km: 6371.0 },
            SpatialKernel::Uniform,
        ),
        (
            DistanceMetric::Haversine { radius_km: 6371.0 },
            SpatialKernel::Epanechnikov,
        ),
        (DistanceMetric::Wgs84, SpatialKernel::Bartlett),
        (DistanceMetric::Euclidean, SpatialKernel::Epanechnikov),
        (
            DistanceMetric::RectangularConley,
            SpatialKernel::BartlettProduct,
        ),
        (
            DistanceMetric::Haversine { radius_km: 6371.0 },
            SpatialKernel::BartlettProduct,
        ),
        (
            DistanceMetric::Haversine { radius_km: 12000.0 },
            SpatialKernel::BartlettProduct,
        ),
        (DistanceMetric::Wgs84, SpatialKernel::BartlettProduct),
    ] {
        let cfg = ConleyConfig {
            distance: metric,
            kernel,
            cutoffs: cutoffs.to_vec(),
            time_kernel: Some(TemporalKernel::NeweyWest { lags: 2 }),
            dof_adj: true,
            vcov_fix: false,
            threads: Some(2),
            ..ConleyConfig::default()
        };
        let input = ConleyInput {
            y: &y,
            x: &x,
            k,
            coord_a: &lat,
            coord_b: &lon,
            time: Some(&time),
            fe_cols: Vec::new(),
            endog_cols: Vec::new(),
            z_excl: None,
            network: None,
        };
        let res = fit_conley(&input, &cfg).expect("fit_conley should succeed");
        let bread = invert_matrix(&xt_x(&x, n, k), k).expect("invert xtx");

        for (m, &c) in cutoffs.iter().enumerate() {
            let mut meat_brute = vec![0.0; k * k];
            for i in 0..n {
                for j in 0..n {
                    let ws = kernel.pair_weight(metric, lat[i], lon[i], lat[j], lon[j], c);
                    let wt =
                        TemporalKernel::NeweyWest { lags: 2 }.weight(time[i].abs_diff(time[j]));
                    let w = ws * wt;
                    if w <= 0.0 {
                        continue;
                    }
                    for a in 0..k {
                        for b in 0..k {
                            meat_brute[a * k + b] += w
                                * (x[i * k + a] * res.residuals[i])
                                * (x[j * k + b] * res.residuals[j]);
                        }
                    }
                }
            }
            let v_brute = sandwich(&bread, &meat_brute, k, (n as f64) / ((n - k) as f64));
            for (idx, &vb) in v_brute.iter().enumerate() {
                let diff = (res.cutoff_results[m].vcov_raw[idx] - vb).abs();
                assert!(
                    diff < 1e-11,
                    "metric={metric:?} c={c} idx={idx} diff={diff}"
                );
            }
        }
    }
}

#[test]
fn hdfe_two_way_singleton_drop_and_absorbed_dof() {
    let fe1 = vec![99, 1, 1, 2, 2, 3, 3, 4, 4];
    let fe2 = vec![10, 10, 20, 10, 20, 30, 40, 30, 40];
    let y = vec![100.0, 2.0, 5.0, 4.0, 9.0, 11.0, 13.0, 15.0, 18.0];
    let x = vec![99.0, 1.0, 2.0, 1.5, 3.0, 4.0, 4.5, 5.0, 6.0];
    let spec = HdfeSpec {
        fe_cols: vec![fe1, fe2],
        drop_singletons: true,
        tol: 1e-13,
        max_iter: 2000,
    };
    let res = absorb_hdfe(&y, &x, 1, &[], 0, &spec).expect("absorb_hdfe");
    assert_eq!(res.n_dropped_singletons, 1);
    assert_eq!(res.kept_indices, vec![1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(res.df_a, 6);
    let mean_y: f64 = res.y_tilde.iter().sum::<f64>() / (res.y_tilde.len() as f64);
    assert!(mean_y.abs() < 1e-11);
}

#[test]
fn twostage_iv_acreg_hdfe_and_sargan_overid() {
    let n = 120;
    let mut y = Vec::with_capacity(n);
    let mut x = Vec::with_capacity(n * 2);
    let mut z = Vec::with_capacity(n * 2);
    let mut lat = Vec::with_capacity(n);
    let mut lon = Vec::with_capacity(n);
    let mut fe1 = Vec::with_capacity(n);
    let mut s = 987654321u64;
    let mut next_u = || -> f64 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
    };
    for i in 0..n {
        let g = (i % 10) as u64;
        fe1.push(g);
        lat.push(23.0 + (i as f64) * 0.02);
        lon.push(90.0 + (i as f64) * 0.02);
        let z1 = next_u() * 2.0 + (g as f64) * 0.2;
        let z2 = next_u() * 2.0 - (g as f64) * 0.1;
        let u_i = next_u() * 0.5;
        let x_exog = next_u();
        let x_endog = 1.2 * z1 - 0.9 * z2 + 0.6 * x_exog + 0.7 * u_i + next_u() * 0.2;
        let y_i = 0.5 * x_exog + 2.5 * x_endog + (g as f64) * 1.1 + u_i;
        x.push(x_exog);
        x.push(x_endog);
        z.push(z1);
        z.push(z2);
        y.push(y_i);
    }

    let cfg = ConleyConfig {
        cutoffs: vec![40.0, 120.0],
        vcov_fix: true,
        ..ConleyConfig::default()
    };
    let input = ConleyInput {
        y: &y,
        x: &x,
        k: 2,
        coord_a: &lat,
        coord_b: &lon,
        time: None,
        fe_cols: vec![fe1],
        endog_cols: vec![1],
        z_excl: Some((&z, 2)),
        network: None,
    };
    let res = fit_conley(&input, &cfg).expect("overidentified 2SLS HDFE should succeed");
    assert!((res.beta[0] - 0.5).abs() < 0.25);
    assert!((res.beta[1] - 2.5).abs() < 0.25);
    assert!(res.first_stage_f.expect("first stage F") > 20.0);
    let sg = res.sargan_overid.expect("Sargan overidentification test");
    assert_eq!(sg.df, 1);
    assert!(sg.stat >= 0.0 && sg.stat.is_finite());
    assert!(sg.p_value > 0.01 && sg.p_value <= 1.0);
    assert_eq!(res.cutoff_results.len(), 2);
}

#[test]
fn pivoted_qr_drops_collinear_columns_and_matches_full_rank() {
    let n = 80;
    let (y, x3, lat, lon, _) = gen_sample(n, 777111);
    // Append a 4th column that is an exact linear combination: 2*x0 - 3*x1 + 0.5*x2
    let mut x4 = Vec::with_capacity(n * 4);
    for i in 0..n {
        let a = x3[i * 3];
        let b = x3[i * 3 + 1];
        let c = x3[i * 3 + 2];
        x4.push(a);
        x4.push(b);
        x4.push(c);
        x4.push(2.0 * a - 3.0 * b + 0.5 * c);
    }

    let cfg_strict = ConleyConfig {
        cutoffs: vec![150.0],
        allow_rank_deficient: false,
        ..ConleyConfig::default()
    };
    let inp4 = ConleyInput {
        y: &y,
        x: &x4,
        k: 4,
        coord_a: &lat,
        coord_b: &lon,
        time: None,
        fe_cols: Vec::new(),
        endog_cols: Vec::new(),
        z_excl: None,
        network: None,
    };
    assert!(fit_conley(&inp4, &cfg_strict).is_err());

    let cfg_qr = ConleyConfig {
        cutoffs: vec![150.0],
        allow_rank_deficient: true,
        compute_hc_suite: true,
        ..ConleyConfig::default()
    };
    let res4 = fit_conley(&inp4, &cfg_qr).expect("pivoted QR should handle collinearity");
    assert_eq!(res4.rank, 3);
    assert_eq!(res4.dropped_collinear.len(), 1);

    let inp3 = ConleyInput {
        y: &y,
        x: &x3,
        k: 3,
        coord_a: &lat,
        coord_b: &lon,
        time: None,
        fe_cols: Vec::new(),
        endog_cols: Vec::new(),
        z_excl: None,
        network: None,
    };
    let res3 = fit_conley(&inp3, &cfg_qr).expect("full-rank fit");
    // Fitted residuals and R^2 must be identical to machine precision
    assert!((res4.r2_within - res3.r2_within).abs() < 1e-12);
    for i in 0..n {
        assert!((res4.residuals[i] - res3.residuals[i]).abs() < 1e-11);
    }
}

#[test]
fn hc_suite_crv1_crv2_crv3_twoway_driscoll_kraay_moran_and_wild_bootstrap() {
    let n = 100;
    let k = 3;
    let (y, x, lat, lon, time) = gen_sample(n, 2026_1230);
    let cl1: Vec<u64> = (0..n).map(|i| (i % 10) as u64).collect();
    let cl2: Vec<u64> = (0..n).map(|i| (i / 20) as u64).collect();

    let cfg = ConleyConfig {
        cutoffs: vec![150.0],
        compute_hc_suite: true,
        compute_moran: true,
        ..ConleyConfig::default()
    };
    let inp = ConleyInput {
        y: &y,
        x: &x,
        k,
        coord_a: &lat,
        coord_b: &lon,
        time: Some(&time),
        fe_cols: Vec::new(),
        endog_cols: Vec::new(),
        z_excl: None,
        network: None,
    };
    let res = fit_conley(&inp, &cfg).expect("fit with HC suite + Moran");
    let s0 = res.se_hc0.as_ref().expect("HC0");
    let s2 = res.se_hc2.as_ref().expect("HC2");
    let s3 = res.se_hc3.as_ref().expect("HC3");
    for j in 0..k {
        assert!(s0[j] < res.se_hc1[j]);
        assert!(s0[j] < s2[j] && s2[j] < s3[j]);
    }
    // Verify compute_hc_vcov HC2 matches directly
    let v2 = compute_hc_vcov(
        &res.x_hat,
        &res.residuals,
        &res.bread,
        &res.leverage,
        n,
        k,
        k,
        0,
        HcType::Hc2,
    )
    .expect("HC2");
    for j in 0..k {
        assert!((v2[j * k + j].sqrt() - s2[j]).abs() < 1e-14);
    }

    // CRV1, CRV2, CRV3
    let c1 = compute_cluster_vcov(
        &res.x_hat,
        &res.residuals,
        &res.bread,
        &cl1,
        n,
        k,
        k,
        0,
        CrvType::Crv1,
    )
    .expect("CRV1");
    let c2 = compute_cluster_vcov(
        &res.x_hat,
        &res.residuals,
        &res.bread,
        &cl1,
        n,
        k,
        k,
        0,
        CrvType::Crv2,
    )
    .expect("CRV2");
    let c3 = compute_cluster_vcov(
        &res.x_hat,
        &res.residuals,
        &res.bread,
        &cl1,
        n,
        k,
        k,
        0,
        CrvType::Crv3,
    )
    .expect("CRV3");
    assert_eq!(c1.n_clusters, 10);
    assert!(c2.se.iter().all(|&v| v > 0.0 && v.is_finite()));

    // Verify CRV3 Woodbury formula against explicit leave-one-cluster-out OLS refits!
    let mut loo_betas: Vec<Vec<f64>> = Vec::new();
    for g in 0..10u64 {
        let mut xg = Vec::new();
        let mut yg = Vec::new();
        for i in 0..n {
            if cl1[i] != g {
                xg.extend_from_slice(&x[i * k..(i + 1) * k]);
                yg.push(y[i]);
            }
        }
        let ng = yg.len();
        let bg = solve_linear(&xt_x(&xg, ng, k), &xt_y(&xg, &yg, ng, k), k).expect("LOO OLS");
        loo_betas.push(bg);
    }
    let mut mean_b = vec![0.0; k];
    for b in &loo_betas {
        for j in 0..k {
            mean_b[j] += b[j] / 10.0;
        }
    }
    for j in 0..k {
        let var_j: f64 = loo_betas
            .iter()
            .map(|b| (b[j] - mean_b[j]).powi(2))
            .sum::<f64>()
            * (9.0 / 10.0);
        assert!(
            (c3.vcov[j * k + j] - var_j).abs() < 1e-11,
            "CRV3 Woodbury mismatch on j={j}: {} vs {}",
            c3.vcov[j * k + j],
            var_j
        );
    }

    // Two-way CGM clustering
    let (_, se_2w, g1, g2) = compute_twoway_cluster_vcov(
        &res.x_hat,
        &res.residuals,
        &res.bread,
        &cl1,
        &cl2,
        n,
        k,
        k,
        0,
        true,
    )
    .expect("two-way CGM");
    assert_eq!((g1, g2), (10, 5));
    assert!(se_2w.iter().all(|&v| v > 0.0 && v.is_finite()));

    // Driscoll-Kraay SCC panel VCE
    let (_, se_dk, t_cnt) = compute_driscoll_kraay_vcov(
        &res.x_hat,
        &res.residuals,
        &res.bread,
        &time,
        n,
        k,
        k,
        0,
        1,
        true,
    )
    .expect("Driscoll-Kraay");
    assert_eq!(t_cnt, 5);
    assert!(se_dk.iter().all(|&v| v > 0.0 && v.is_finite()));

    // Moran's I verified against brute-force O(N^2) formula
    let mr = res.moran.expect("Moran's I");
    let mean_u = res.residuals.iter().sum::<f64>() / (n as f64);
    let mut s0_brute = 0.0;
    let mut num_brute = 0.0;
    let mut den_brute = 0.0;
    for i in 0..n {
        let zi = res.residuals[i] - mean_u;
        den_brute += zi * zi;
        for j in 0..n {
            if i == j {
                continue;
            }
            let d = haversine_km(lat[i], lon[i], lat[j], lon[j], 6371.0);
            let w = SpatialKernel::Bartlett.weight(d, 150.0);
            if w > 0.0 {
                s0_brute += w;
                num_brute += w * zi * (res.residuals[j] - mean_u);
            }
        }
    }
    let i_brute = ((n as f64) / s0_brute) * (num_brute / den_brute);
    assert!((mr.moran_i - i_brute).abs() < 1e-12);
    assert!(mr.p_value >= 0.0 && mr.p_value <= 1.0);

    // Wild bootstrap (Rademacher + Webb-6 on spatial blocks)
    let blocks = spatial_block_ids(&lat, &lon, 4);
    let wb = wild_cluster_bootstrap(
        &res.beta,
        &res.x_hat,
        &res.residuals,
        &res.bread,
        &blocks,
        n,
        k,
        &WildBootstrapConfig {
            reps: 199,
            weights: WildWeight::Webb6,
            seed: 42,
            alpha: 0.05,
        },
    )
    .expect("wild bootstrap");
    assert_eq!(wb.reps, 199);
    assert!(wb.se.iter().all(|&v| v > 0.0 && v.is_finite()));
    for j in 0..k {
        assert!(wb.ci_low[j] < wb.ci_high[j]);
    }

    // Verify BallTree::morans_i standalone matches
    let tree = BallTree::build(DistanceMetric::default(), &lat, &lon).expect("tree");
    let mr2 = tree
        .morans_i(&res.residuals, 150.0, SpatialKernel::Bartlett)
        .expect("standalone moran");
    assert!((mr.moran_i - mr2.moran_i).abs() < 1e-14);
}

#[test]
fn network_shortest_path_hac_and_scpc() {
    let edges = vec![(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 4, 2.0)];
    let graph = NetworkGraph::from_edges(5, &edges, false).expect("graph");
    let reached = graph
        .shortest_paths_within_cutoff(0, 2.5)
        .expect("dijkstra");
    assert_eq!(reached, vec![(0, 0.0), (1, 1.0), (2, 2.0)]);

    let (y, x, lat, lon, _) = gen_sample(40, 20261231);
    let node_ids: Vec<usize> = (0..40).map(|i| i % 5).collect();
    let cfg = ConleyConfig {
        cutoffs: vec![2.5],
        ..ConleyConfig::default()
    };
    let input = ConleyInput {
        y: &y,
        x: &x,
        k: 3,
        coord_a: &lat,
        coord_b: &lon,
        time: None,
        fe_cols: Vec::new(),
        endog_cols: Vec::new(),
        z_excl: None,
        network: Some((&graph, &node_ids)),
    };
    let res = fit_conley(&input, &cfg).expect("network HAC");
    let scpc = compute_scpc(
        &res.beta,
        &res.x_hat,
        &res.residuals,
        &res.bread,
        &lat,
        &lon,
        res.k,
        &ScpcConfig::default(),
    )
    .expect("scpc");
    assert!(scpc.c_calibrated > 0.0);
    assert!(scpc.cv_scpc.iter().all(|&cv| cv >= 1.96));
    assert!(scpc.se_scpc.iter().all(|&se| se > 0.0 && se.is_finite()));
}

#[test]
fn wgs84_and_binary_roundtrip_and_error_guards() {
    let d_sph = haversine_km(23.8103, 90.4125, 22.3569, 91.7832, 6371.0);
    let d_wgs = wgs84_vincenty_km(23.8103, 90.4125, 22.3569, 91.7832);
    assert!((d_sph - d_wgs).abs() < 2.0, "d_sph={d_sph}, d_wgs={d_wgs}");

    let ds = ConleyBinaryDataset {
        n: 4,
        k: 2,
        kernel_id: 0,
        time_lags: 1,
        cutoff_km: 100.0,
        radius_km: 6371.0,
        flags: 3,
        x: vec![1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0],
        y: vec![1.0, 2.0, 3.0, 4.0],
        lat: vec![23.0, 23.1, 23.2, 23.3],
        lon: vec![90.0, 90.1, 90.2, 90.3],
        time: Some(vec![1, 2, 1, 2]),
    };
    let bytes = ds.to_bytes().expect("encode");
    let decoded = ConleyBinaryDataset::from_bytes(&bytes).expect("decode");
    assert_eq!(decoded.n, 4);
    assert_eq!(decoded.time, Some(vec![1, 2, 1, 2]));

    assert!(ConleyBinaryDataset::from_bytes(b"BAD").is_err());
    assert!(ConleyBinaryDataset::from_bytes(&bytes[..bytes.len() - 4]).is_err());
}

#[test]
fn bartlett_product_diagonal_corner_not_pruned_by_ball_tree() {
    let dlat = 85.0 / 111.0;
    let dlon = 85.0 / (111.0 * (23.0_f64).to_radians().cos());
    let lat = vec![23.0, 23.0 + dlat, 24.5, 24.5 + dlat];
    let lon = vec![90.0, 90.0 + dlon, 91.0, 91.0 + dlon];
    let x = vec![1.0, 0.2, 1.0, 1.3, 1.0, -0.7, 1.0, 2.1];
    let y = vec![1.0, 2.4, 0.2, 3.8];

    for metric in [
        DistanceMetric::Haversine { radius_km: 6371.0 },
        DistanceMetric::Haversine { radius_km: 12000.0 },
        DistanceMetric::Wgs84,
        DistanceMetric::RectangularConley,
    ] {
        let cfg = ConleyConfig {
            distance: metric,
            kernel: SpatialKernel::BartlettProduct,
            cutoffs: vec![100.0],
            dof_adj: false,
            threads: Some(1),
            ..ConleyConfig::default()
        };
        let input = ConleyInput {
            y: &y,
            x: &x,
            k: 2,
            coord_a: &lat,
            coord_b: &lon,
            time: None,
            fe_cols: Vec::new(),
            endog_cols: Vec::new(),
            z_excl: None,
            network: None,
        };
        let res = fit_conley(&input, &cfg).expect("fit_conley");
        let bread = invert_matrix(&xt_x(&x, 4, 2), 2).expect("bread");
        let mut meat_brute = vec![0.0; 4];
        for i in 0..4 {
            for j in 0..4 {
                let w = SpatialKernel::BartlettProduct
                    .pair_weight(metric, lat[i], lon[i], lat[j], lon[j], 100.0);
                if w <= 0.0 {
                    continue;
                }
                for a in 0..2 {
                    for b in 0..2 {
                        meat_brute[a * 2 + b] += w
                            * (x[i * 2 + a] * res.residuals[i])
                            * (x[j * 2 + b] * res.residuals[j]);
                    }
                }
            }
        }
        let v_brute = sandwich(&bread, &meat_brute, 2, 1.0);
        for (idx, &vb) in v_brute.iter().enumerate() {
            assert!(
                (res.cutoff_results[0].vcov_raw[idx] - vb).abs() < 1e-12,
                "metric={metric:?} idx={idx}"
            );
        }
    }
}

#[test]
fn balanced_panel_scpc_collapses_colocated_locations() {
    let n_loc = 25usize;
    let n_per = 10usize;
    let n = n_loc * n_per;
    let k = 2usize;

    let mut s = 2026123199u64;
    let mut next_u = || -> f64 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
    };

    let mut loc_lat = Vec::with_capacity(n_loc);
    let mut loc_lon = Vec::with_capacity(n_loc);
    for r in 0..5 {
        for c in 0..5 {
            loc_lat.push(22.0 + (r as f64) * 0.8);
            loc_lon.push(88.0 + (c as f64) * 0.8);
        }
    }

    let mut lat = Vec::with_capacity(n);
    let mut lon = Vec::with_capacity(n);
    let mut x = Vec::with_capacity(n * k);
    let mut y = Vec::with_capacity(n);
    for l in 0..n_loc {
        let loc_err = 0.4 * (loc_lat[l] - 23.6) + next_u() * 0.5;
        for _t in 0..n_per {
            lat.push(loc_lat[l]);
            lon.push(loc_lon[l]);
            let x1 = next_u() * 2.0;
            x.push(1.0);
            x.push(x1);
            y.push(1.0 + 1.8 * x1 + loc_err + next_u() * 0.3);
        }
    }

    let cfg = ConleyConfig {
        cutoffs: vec![120.0],
        ..ConleyConfig::default()
    };
    let input = ConleyInput {
        y: &y,
        x: &x,
        k,
        coord_a: &lat,
        coord_b: &lon,
        time: None,
        fe_cols: Vec::new(),
        endog_cols: Vec::new(),
        z_excl: None,
        network: None,
    };
    let res = fit_conley(&input, &cfg).expect("panel OLS");
    let scpc = compute_scpc(
        &res.beta,
        &res.x_hat,
        &res.residuals,
        &res.bread,
        &lat,
        &lon,
        res.k,
        &ScpcConfig::default(),
    )
    .expect("panel scpc");
    assert_eq!(scpc.n_spatial_nodes, n_loc);
    assert!(scpc.c_calibrated > 0.0 && scpc.c_calibrated.is_finite());
    assert!(scpc.se_scpc.iter().all(|&v| v > 0.0 && v.is_finite()));
    assert!(scpc.cv_scpc.iter().all(|&cv| cv >= 1.96 && cv.is_finite()));

    let mut sum_x = vec![0.0; n_loc * k];
    let ones_res = vec![1.0; n_loc];
    for i in 0..n {
        let l = i / n_per;
        for j in 0..k {
            sum_x[l * k + j] += res.x_hat[i * k + j] * res.residuals[i];
        }
    }
    let scpc_agg = compute_scpc(
        &res.beta,
        &sum_x,
        &ones_res,
        &res.bread,
        &loc_lat,
        &loc_lon,
        k,
        &ScpcConfig::default(),
    )
    .expect("pre-aggregated scpc");
    assert!((scpc.c_calibrated - scpc_agg.c_calibrated).abs() < 1e-12);
    for j in 0..k {
        assert!((scpc.se_scpc[j] - scpc_agg.se_scpc[j]).abs() < 1e-12);
        assert!((scpc.cv_scpc[j] - scpc_agg.cv_scpc[j]).abs() < 1e-12);
    }
}
