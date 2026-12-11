use super::*;
use crate::gaussian::{fused_qtt_to_mpo, AnisoMixture2D};
use crate::mpo_contract::{max_sampled_mpo_relative_diff, sampled_relative_l2_vs_aniso_grid};

#[test]
fn patched_treetn_mpo_contraction_matches_global_and_reference() {
    let (r, box_l) = (4, 1.0);
    let left_mix = AnisoMixture2D::random(2, 0.8, 0.2, 2.0, 1);
    let right_mix = AnisoMixture2D::random(2, 0.8, 0.2, 2.0, 2);
    let left_qtt = left_mix
        .to_interpolative_qtt(r, box_l, 10, 1e-8, 1e-9)
        .unwrap();
    let right_qtt = right_mix
        .to_interpolative_qtt(r, box_l, 10, 1e-8, 1e-9)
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
    assert!(partitioned_treetn_n_params(&patched_tree) > 0);
    let patched = prepared.finish_treetn_output(patched_tree).unwrap();
    assert!(patched.n_patches >= 1);
    assert!(patched.max_patch_bond <= cap);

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
        patched_error < 1e-4,
        "patched relative L2 error={patched_error:.3e}"
    );
    let diff = max_sampled_mpo_relative_diff(&global_mpo, &patched.mpo, r, 64, 19).unwrap();
    assert!(diff < 1e-4, "global vs patched relative diff={diff:.3e}");
}
