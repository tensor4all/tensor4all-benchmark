use super::*;
use crate::elementwise::{max_rel_error_vs_product, AciTolerance};
use crate::gaussian::AnisoMixture2D;

struct Fixture {
    sites: Vec<DynIndex>,
    left_mix: AnisoMixture2D,
    right_mix: AnisoMixture2D,
    left: SimpleTT<f64>,
    right: SimpleTT<f64>,
    patched_left: PartitionedTreeTN<usize>,
    patched_right: PartitionedTreeTN<usize>,
}

fn fixture() -> Fixture {
    let (r, box_l) = (6, 1.0);
    let left_mix = AnisoMixture2D::random(2, 0.8, 0.15, 2.0, 1);
    let right_mix = AnisoMixture2D::random(2, 0.8, 0.15, 2.0, 2);
    let left = left_mix
        .to_interpolative_qtt(r, box_l, 12, 1e-9, 1e-10)
        .unwrap();
    let right = right_mix
        .to_interpolative_qtt(r, box_l, 12, 1e-9, 1e-10)
        .unwrap();
    let sites = fused_site_indices(r);
    let options = NormPatchedInputOptions {
        rtol: 1e-8,
        max_bond_dim: crate::gaussian_input::PATCH_CAP,
        strategy: PatchSplitStrategy::Sequential,
    };
    let patched_left = patched_input_from_global(&left, &sites, options).unwrap();
    let patched_right = patched_input_from_global(&right, &sites, options).unwrap();
    Fixture {
        sites,
        left_mix,
        right_mix,
        left,
        right,
        patched_left,
        patched_right,
    }
}

#[test]
fn bridge_preserves_values_and_site_indices() {
    let Fixture { sites, left, .. } = fixture();
    let bridged = tt_to_patch_treetn(&left, &sites).unwrap();
    let patched =
        PartitionedTreeTN::from_subdomains(vec![SubDomainTreeTN::from_treetn(bridged).unwrap()])
            .unwrap();
    let (_, subdomain) = patched.iter().next().unwrap();
    for sample in sample_grid_indices(left.len(), 32, 9) {
        let bits = index_to_bits(sample, left.len());
        let fused: Vec<_> = bits.into_iter().map(|bit| bit * 3).collect();
        assert!(
            (eval_patched(&patched, &sites, &fused).unwrap() - left.evaluate(&fused).unwrap())
                .abs()
                < 1e-10
        );
    }
    let all_sites = subdomain.all_indices();
    for site in &sites {
        assert!(all_sites.iter().any(|index| index == site));
    }
}

#[test]
fn fit_and_aci_patched_products_match_the_reference() {
    let Fixture {
        sites,
        left_mix,
        right_mix,
        left,
        right,
        patched_left,
        patched_right,
    } = fixture();
    for (engine, global_algo, aci_tolerance) in [
        (
            PatchedEngine::FitTreetn,
            ElementwiseAlgo::Fit,
            AciTolerance::Absolute,
        ),
        (
            PatchedEngine::Aci,
            ElementwiseAlgo::Aci,
            AciTolerance::ScaleRelative,
        ),
    ] {
        let global =
            elementwise_product(global_algo, &left, &right, 1e-8, 256, aci_tolerance).unwrap();
        let patched = patched_elementwise(
            &patched_left,
            &patched_right,
            &sites,
            PatchedProductOptions {
                engine,
                product_tol: 1e-10,
                product_max_bond_dim: 256,
                rtol: 1e-8,
                max_bond_dim: crate::gaussian_input::PATCH_CAP,
            },
        )
        .unwrap();
        let global_error = max_rel_error_vs_product(&global, &left_mix, &right_mix, 6, 1.0, 64, 17);
        let patched_error =
            max_rel_error_patched(&patched, &sites, &left_mix, &right_mix, 1.0, 64, 17).unwrap();
        assert!(
            global_error < 1e-4,
            "{engine:?}: global error={global_error:.3e}"
        );
        assert!(
            patched_error < 1e-4,
            "{engine:?}: patched error={patched_error:.3e}"
        );
        assert!(max_patch_bond(&patched) <= crate::gaussian_input::PATCH_CAP);
    }
}

fn assert_partition_disjoint(partitioned: &PartitionedTreeTN<usize>, sites: &[DynIndex]) {
    let projectors: Vec<_> = partitioned.iter().map(|(proj, _)| proj).collect();
    for (i, left) in projectors.iter().enumerate() {
        for right in &projectors[i + 1..] {
            assert!(
                left.intersection(right).is_none(),
                "two output patches have overlapping projectors"
            );
        }
    }
    let total_points = 1usize << (2 * sites.len());
    for flat in 0..total_points {
        let mut fused = Vec::with_capacity(sites.len());
        let mut rem = flat;
        for _ in 0..sites.len() {
            fused.push(rem & 3);
            rem >>= 2;
        }
        let owners = projectors
            .iter()
            .filter(|proj| {
                sites
                    .iter()
                    .zip(&fused)
                    .all(|(site, &value)| proj.get(site).is_none_or(|fixed| fixed == value))
            })
            .count();
        assert!(
            owners <= 1,
            "grid point {fused:?} claimed by {owners} patches"
        );
    }
}

#[test]
fn multi_patch_splitting_respects_cap_and_matches_reference() {
    let (r, box_l) = (4, 1.0);
    let left_mix = AnisoMixture2D::random(2, 0.8, 0.2, 2.0, 1);
    let right_mix = AnisoMixture2D::random(2, 0.8, 0.2, 2.0, 2);
    let left = left_mix
        .to_interpolative_qtt(r, box_l, 18, 1e-9, 1e-10)
        .unwrap();
    let right = right_mix
        .to_interpolative_qtt(r, box_l, 18, 1e-9, 1e-10)
        .unwrap();
    let sites = fused_site_indices(r);
    // Cap below the post-1e-6 rank (and above the 1-split ceiling of 4) so
    // patching splits cleanly in one level.
    let tight_cap = 6;
    let rtol = 1e-6;
    let options = NormPatchedInputOptions {
        rtol,
        max_bond_dim: tight_cap,
        strategy: PatchSplitStrategy::ExactParameterGain,
    };
    let patched_left = patched_input_from_global(&left, &sites, options).unwrap();
    let patched_right = patched_input_from_global(&right, &sites, options).unwrap();
    assert!(
        patched_left.len() > 1 || patched_right.len() > 1,
        "expected tight cap {tight_cap} to trigger splitting"
    );
    assert!(max_patch_bond(&patched_left) <= tight_cap);
    assert!(max_patch_bond(&patched_right) <= tight_cap);
    assert!(total_params(&patched_left, &sites).unwrap() > 0);
    assert_eq!(
        total_params(&patched_left, &sites).unwrap(),
        crate::patched_mpo::partitioned_treetn_n_params(&patched_left)
    );

    for engine in [PatchedEngine::FitTreetn, PatchedEngine::Aci] {
        let product = patched_elementwise(
            &patched_left,
            &patched_right,
            &sites,
            PatchedProductOptions {
                engine,
                product_tol: 1e-8,
                product_max_bond_dim: tight_cap,
                rtol,
                max_bond_dim: tight_cap,
            },
        )
        .unwrap();
        assert!(
            product.len() > 1,
            "{engine:?}: expected multi-patch output, got {} patch(es)",
            product.len()
        );
        assert_partition_disjoint(&product, &sites);
        assert!(max_patch_bond(&product) <= tight_cap);
        assert!(total_params(&product, &sites).unwrap() > 0);
        assert_eq!(
            total_params(&product, &sites).unwrap(),
            crate::patched_mpo::partitioned_treetn_n_params(&product)
        );
        let bonds = sorted_patch_max_bonds(&product);
        assert_eq!(bonds.len(), product.len());
        assert_eq!(bonds.last().copied(), Some(max_patch_bond(&product)));
        let error =
            sampled_relative_l2_patched(&product, &sites, &left_mix, &right_mix, box_l, 64, 23)
                .unwrap();
        // Tolerance gate tight to the configured rtol = 1e-6 (allowing a small
        // factor for input + product truncation and 64-point sampling).
        assert!(
            error < 5.0 * rtol,
            "{engine:?}: sampled relative L2={error:.3e} (limit {:.3e})",
            5.0 * rtol
        );
    }
}

#[test]
fn interior_fixed_site_uses_compact_copy_selector() {
    let sites = fused_site_indices(3);
    let left_bond = DynIndex::new_dyn(3);
    let right_bond = DynIndex::new_dyn(3);
    let selector = one_hot_tensor(Some(&left_bond), &sites[1], Some(&right_bond), 2, 1.5).unwrap();
    let dense = selector.to_vec::<f64>().unwrap();
    assert_eq!(dense.len(), 3 * 4 * 3);
    for r in 0..3 {
        for s in 0..4 {
            for l in 0..3 {
                let want = if l == r && s == 2 { 1.5 } else { 0.0 };
                assert!((dense[l + 3 * (s + 4 * r)] - want).abs() < 1e-12);
            }
        }
    }

    // Build a 2-site free train with interior bond dim 3 and embed it with
    // site 1 fixed, then verify SubDomainTreeTN::new and eval_patched work.
    let c0 = tensor3_from_data((0..12).map(|k| (k as f64 + 1.0) * 0.1).collect(), 1, 4, 3).unwrap();
    let c2 = tensor3_from_data((0..12).map(|k| (k as f64 + 1.0) * 0.2).collect(), 3, 4, 1).unwrap();
    let free_tt = SimpleTT::new(vec![c0, c2]).unwrap();
    let projector = Projector::from_pairs([(sites[1].clone(), 2)]).unwrap();
    let tree = embed_free(
        &Restricted::Train(free_tt.clone()),
        &sites,
        &projector,
        &[0, 2],
    )
    .unwrap();
    let subdomain = SubDomainTreeTN::new(tree, projector).unwrap();
    let partitioned = PartitionedTreeTN::from_subdomains(vec![subdomain]).unwrap();
    for s0 in 0..4 {
        for s1 in 0..4 {
            for s2 in 0..4 {
                let got = eval_patched(&partitioned, &sites, &[s0, s1, s2]).unwrap();
                let want = if s1 == 2 {
                    free_tt.evaluate(&[s0, s2]).unwrap()
                } else {
                    0.0
                };
                assert!((got - want).abs() < 1e-12);
            }
        }
    }
}
