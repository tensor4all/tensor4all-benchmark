use super::*;
use crate::gaussian::{fused_qtt_to_mpo, AnisoMixture2D};
use crate::mpo_contract::{max_sampled_mpo_relative_diff, sampled_relative_l2_vs_aniso_grid};

#[test]
fn patched_treetn_mpo_contraction_matches_global_and_reference() {
    let (r, box_l) = (4, 1.0);
    let left_mix = AnisoMixture2D::random(2, 0.8, 0.2, 2.0, 1);
    let right_mix = AnisoMixture2D::random(2, 0.8, 0.2, 2.0, 2);
    let left_qtt = left_mix
        .to_interpolative_qtt(r, box_l, 18, 1e-9, 1e-10)
        .unwrap();
    let right_qtt = right_mix
        .to_interpolative_qtt(r, box_l, 18, 1e-9, 1e-10)
        .unwrap();
    let left = fused_qtt_to_mpo(&left_qtt).unwrap();
    let right = fused_qtt_to_mpo(&right_qtt).unwrap();

    // Cap below the post-1e-6 rank so patching splits cleanly without deep recursion.
    let (left_tt, right_tt) = mpo_pair_to_tensortrains(&left, &right).unwrap();
    let cap = 6;
    let rtol = 1e-6;
    let prepared = PatchedMpoPair::from_tensortrains(left_tt, right_tt, rtol, cap).unwrap();
    let (left_patches, right_patches) = prepared.input_patch_counts();
    let (left_chi, right_chi) = prepared.input_patch_max_bonds();
    let (left_params, right_params) = prepared.input_patch_n_params();
    assert!(left_patches >= 1 && right_patches >= 1);
    assert!(left_patches > 1 || right_patches > 1);
    assert!(left_chi <= cap && right_chi <= cap);
    assert!(left_params > 0 && right_params > 0);

    let global_tt = prepared.contract_fit_global(rtol, 256).unwrap();
    let global_mpo = prepared.finish_global_output(&global_tt).unwrap();

    let patched_tree = prepared.contract_fit_treetn_partitioned(rtol, cap).unwrap();
    let projectors: Vec<_> = patched_tree.iter().map(|(proj, _)| proj).collect();
    for (i, left_proj) in projectors.iter().enumerate() {
        for right_proj in &projectors[i + 1..] {
            assert!(
                left_proj.intersection(right_proj).is_none(),
                "two output MPO patches have overlapping projectors"
            );
        }
    }
    let output_sites = patched_tree
        .values()
        .next()
        .expect("non-empty output partition")
        .all_indices();
    for flat in 0..(1usize << output_sites.len()) {
        let owners = projectors
            .iter()
            .filter(|proj| {
                output_sites.iter().enumerate().all(|(bit, site)| {
                    proj.get(site)
                        .is_none_or(|fixed| fixed == ((flat >> bit) & 1))
                })
            })
            .count();
        assert!(
            owners <= 1,
            "MPO grid point {flat} claimed by {owners} patches"
        );
    }
    assert!(partitioned_treetn_n_params(&patched_tree) > 0);
    let patched = prepared.finish_treetn_output(patched_tree).unwrap();
    assert!(
        patched.n_patches > 1,
        "expected multi-patch MPO output, got {}",
        patched.n_patches
    );
    assert!(patched.max_patch_bond <= cap);
    assert_eq!(patched.patch_max_bonds.len(), patched.n_patches);
    assert!(patched.patch_max_bonds.windows(2).all(|w| w[0] <= w[1]));
    assert_eq!(
        patched.patch_max_bonds.last().copied(),
        Some(patched.max_patch_bond)
    );

    let grid_step = 2.0 * box_l / (1usize << r) as f64;
    let patched_error = sampled_relative_l2_vs_aniso_grid(
        &patched.mpo,
        grid_step,
        &left_mix,
        &right_mix,
        r,
        box_l,
        64,
        13,
    )
    .unwrap();
    assert!(
        patched_error < 10.0 * rtol,
        "patched relative L2 error={patched_error:.3e} (limit {:.3e})",
        10.0 * rtol
    );
    let diff = max_sampled_mpo_relative_diff(&global_mpo, &patched.mpo, r, 64, 19).unwrap();
    assert!(
        diff < 5.0 * rtol,
        "global vs patched relative diff={diff:.3e} (limit {:.3e})",
        5.0 * rtol
    );
}

#[test]
fn partitioned_treetn_n_params_excludes_projected_axes_and_structure_cores() {
    let x0 = DynIndex::new_dyn(2);
    let z0 = DynIndex::new_dyn(2);
    let x1 = DynIndex::new_dyn(2);
    let z1 = DynIndex::new_dyn(2);
    let bond = DynIndex::new_dyn(3);

    let t0 = tensor4all_core::IdxTensor::from_dense(
        vec![x0.clone(), z0.clone(), bond.clone()],
        vec![1.0; 2 * 2 * 3],
    )
    .unwrap();
    let t1 = tensor4all_core::IdxTensor::from_dense(
        vec![bond.clone(), x1.clone(), z1.clone()],
        vec![1.0; 3 * 2 * 2],
    )
    .unwrap();
    let chain = tensor4all_treetn::TreeTN::from_tensors(vec![t0, t1], vec![0usize, 1]).unwrap();

    // Unprojected: 2*2*3 + 3*2*2 = 24.
    let unprojected =
        tree::PartitionedTreeTN::from_subdomains(vec![tree::SubDomainTreeTN::from_treetn(
            chain.clone(),
        )
        .unwrap()])
        .unwrap();
    assert_eq!(partitioned_treetn_n_params(&unprojected), 24);

    // Partially projected at node 0 (x0 fixed, z0 free):
    // node 0 counts 1*2*3 = 6 (excluding the zeroed x0 slice), node 1 counts 3*2*2 = 12 -> 18.
    let partial = tree::PartitionedTreeTN::from_subdomains(vec![tree::SubDomainTreeTN::new(
        chain.clone(),
        tree::Projector::from_pairs([(x0.clone(), 0)]).unwrap(),
    )
    .unwrap()])
    .unwrap();
    assert_eq!(partitioned_treetn_n_params(&partial), 18);

    // Splitting on x0 into two patches with the same bond dim preserves the
    // node-0 total (6 + 6 = 12 instead of inflating to 24).
    let split = tree::PartitionedTreeTN::from_subdomains(vec![
        tree::SubDomainTreeTN::new(
            chain.clone(),
            tree::Projector::from_pairs([(x0.clone(), 0)]).unwrap(),
        )
        .unwrap(),
        tree::SubDomainTreeTN::new(
            chain.clone(),
            tree::Projector::from_pairs([(x0.clone(), 1)]).unwrap(),
        )
        .unwrap(),
    ])
    .unwrap();
    assert_eq!(partitioned_treetn_n_params(&split), 36);

    // Fully projected at node 0 (both x0 and z0 fixed):
    // node 0 is a pure structure core (contributes 0), node 1 counts 3*2*2 = 12.
    let fully_projected_node =
        tree::PartitionedTreeTN::from_subdomains(vec![tree::SubDomainTreeTN::new(
            chain,
            tree::Projector::from_pairs([(x0, 0), (z0, 1)]).unwrap(),
        )
        .unwrap()])
        .unwrap();
    assert_eq!(partitioned_treetn_n_params(&fully_projected_node), 12);
}
