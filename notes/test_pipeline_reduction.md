# Test pipeline reduction (2026-11-14)

Goal: divide the time and memory of the test pipeline by 4-5 (unit tests fast; convergence / MG-level / scaling studies are benchmarks).

## Method and caveats

- A serial `-n 0` run of the whole of tests/test_jax in one process thrashed (3 GB RSS, swap full, 6 % in 20 min), so the inventory was taken in chunks (fresh process per 10-25 files) under the memory guard, with live per-test durations. The machine was shared with other agents and loaded (load 6-8), so absolute seconds are inflated and noisy; the ranking is what is reliable.
- tests/test_jax/linear_approximation was swept with a 20 s (first chunks 45 s) per-test cap: a test marked capped is `>= cap`, its real time is higher (earlier uncapped partial run: test_dg_multigrid_with_a_chebyshev_smoother 420 s, test_a_non_conforming_interface_reproduces_a_linear_field[dg] 234 s, [nitsche] 179 s, test_the_nitsche_container_declares_its_dirichlet_rows 162 s, test_c0_q2_converges_at_order_three_on_the_ball 162 s, test_the_laplacian_converges_at_order_p_plus_one[dg-1-1.8] 162 s).
- Swept: all of test_jax except linear_approximation chunks l14-l20 (test_h* to test_z*, about a third of the directory); test_common and test_torch were NOT measured.
- The persistent compilation cache (~/.scimba/jax_compilation_cache) is on in tests/test_jax/conftest.py: warm re-runs are faster than the CI's cold runs; use SCIMBA_DISABLE_JAX_CACHE=1 for a before/after comparison.
- Peak memory (summed process tree, serial): ROM 3.0 GB, linear_approximation chunks 1.9 - 4.1 GB, dev_guides 1.9 GB, the other directories < 1 GB.

## Wall time per area (serial, loaded machine)

| area | time |
|---|---|
| non-LA non-ROM directories (junit) | 947 s |
| rom (uncapped run) | 863 s |
| linear_approximation l00 (uncapped partial + capped) | ~1900 s |
| linear_approximation l01 | ~2100 (35 min wall) s |

## Per file (seconds, sum of measured tests)

| s | file |
|---|---|
| 1568 | tests/test_jax/linear_approximation/test_block_structured_3d.py |
| 957 | tests/test_jax/linear_approximation/test_block_structured_nitsche_vector_elements.py |
| 848 | tests/test_jax/linear_approximation/test_block_structured_vector_elements.py |
| 508 | tests/test_jax/linear_approximation/test_block_structured_3d_curved.py |
| 436 | tests/test_jax/rom/test_reduced_models.py |
| 290 | tests/test_jax/rom/test_nonlinear_rom.py |
| 248 | tests/test_jax/linear_approximation/test_multigrid_refresh.py |
| 236 | tests/test_jax/linear_approximation/test_multigrid_vector_element.py |
| 221 | tests/test_jax/linear_approximation/test_fast_diagonalisation_smoother.py |
| 218 | tests/test_jax/linear_approximation/test_block_structured_scheme.py |
| 214 | tests/test_jax/linear_approximation/test_point_location.py |
| 192 | tests/test_jax/linear_approximation/test_block_structured_block_linearization.py |
| 177 | tests/test_jax/linear_approximation/test_multigrid_3d_unstructured_and_blocks.py |
| 177 | tests/test_jax/linear_approximation/test_gmsh_io.py |
| 158 | tests/test_jax/linear_approximation/test_pre_computation.py |
| 128 | tests/test_jax/linear_approximation/test_gk_products_options.py |
| 114 | tests/test_jax/linear_approximation/test_gk_products.py |
| 101 | tests/test_jax/linear_approximation/test_multigrid_maxwell.py |
| 97 | tests/test_jax/linear_approximation/test_multigrid_block_linearization.py |
| 92 | tests/test_jax/linear_approximation/test_patch_fast_diagonalisation.py |
| 84 | tests/test_jax/linear_approximation/test_schwarz_modes.py |
| 82 | tests/test_jax/linear_approximation/test_multigrid_3d.py |
| 80 | tests/test_jax/linear_approximation/test_hermite_bezier_cells.py |
| 79 | tests/test_jax/linear_approximation/test_hb_pole.py |
| 75 | tests/test_jax/linear_approximation/test_schwarz_stars.py |
| 74 | tests/test_jax/linear_approximation/test_per_solve_preconditioners.py |
| 72 | tests/test_jax/linear_approximation/test_post_processing_solve.py |
| 70 | tests/test_jax/linear_approximation/test_galerkin_coarse_blocks.py |
| 68 | tests/test_jax/linear_approximation/test_multigrid_dg.py |
| 65 | tests/test_jax/linear_approximation/test_hermite_bezier_blocks.py |
| 63 | tests/test_jax/linear_approximation/test_phifem_scheme.py |
| 63 | tests/test_jax/linear_approximation/test_per_solve_compliance.py |
| 61 | tests/test_jax/linear_approximation/test_pre_computation_containers.py |
| 60 | tests/test_jax/linear_approximation/test_block_structured_mesh.py |
| 60 | tests/test_jax/linear_approximation/test_helmholtz_csl.py |
| 59 | tests/test_jax/linear_approximation/test_fe_consistent_mass.py |
| 57 | tests/test_jax/rom/test_reduced_basis.py |
| 55 | tests/test_jax/linear_approximation/test_dg_multi_space_boundary_terms.py |
| 50 | tests/test_jax/linear_approximation/test_differentiable_geometry.py |
| 49 | tests/test_jax/linear_approximation/test_nodal_poles.py |
| 47 | tests/test_jax/linear_approximation/test_block_schur_spaces.py |
| 45 | tests/test_jax/linear_approximation/test_hermite_bezier.py |
| 43 | tests/test_jax/linear_approximation/test_coloured_jacobi_container.py |
| 42 | tests/test_jax/linear_approximation/test_isoparametric_hb.py |
| 40 | tests/test_jax/linear_approximation/test_fast_assembly_dg.py |
| 40 | tests/test_jax/nonlinear_approximation/optimizers/test_dsgnar.py |
| 40 | tests/test_jax/linear_approximation/test_periodic_lagrange_factor.py |
| 40 | tests/test_jax/linear_approximation/test_fast_assembly.py |
| 38 | tests/test_jax/linear_approximation/test_schwarz.py |
| 38 | tests/test_jax/linear_approximation/test_fem_block_linearization.py |
| 37 | tests/test_jax/linear_approximation/test_helmholtz_dg_pml.py |
| 34 | tests/test_jax/linear_approximation/test_hermite_bezier_parametric.py |
| 34 | tests/test_jax/linear_approximation/test_container_learnable_coefficient.py |
| 32 | tests/test_jax/linear_approximation/test_interface_flux.py |
| 32 | tests/test_jax/linear_approximation/test_schwarz_vector_elements.py |
| 31 | tests/test_jax/rom/test_structured_basis.py |
| 30 | tests/test_jax/linear_approximation/test_fourier_toroidal_fem.py |

## Top 100 tests

| s | test |
|---|---|
| 420.7  | tests/test_jax/linear_approximation/test_block_structured_3d.py::test_dg_multigrid_with_a_chebyshev_smoother |
| 234.0  | tests/test_jax/linear_approximation/test_block_structured_3d.py::test_a_non_conforming_interface_reproduces_a_linear_field[dg] |
| 179.4  | tests/test_jax/linear_approximation/test_block_structured_3d.py::test_a_non_conforming_interface_reproduces_a_linear_field[nitsche] |
| 163.5  | tests/test_jax/linear_approximation/test_block_structured_3d_curved.py::test_curved_interfaces_pair_the_same_points |
| 162.4  | tests/test_jax/linear_approximation/test_block_structured_3d_curved.py::test_c0_q2_converges_at_order_three_on_the_ball |
| 162.3  | tests/test_jax/linear_approximation/test_block_structured_3d.py::test_the_nitsche_container_declares_its_dirichlet_rows |
| 161.9  | tests/test_jax/linear_approximation/test_block_structured_3d.py::test_the_laplacian_converges_at_order_p_plus_one[dg-1-1.8] |
| 156.1  | tests/test_jax/rom/test_reduced_models.py::test_dg_rom_parametric_velocity_galerkin_and_lspg |
| 135.9  | tests/test_jax/rom/test_nonlinear_rom.py::test_dg_nonlinear |
| 128.1  | tests/test_jax/linear_approximation/test_block_structured_3d.py::test_b_splines_per_patch_reproduce_a_linear_field |
| 78.0  | tests/test_jax/linear_approximation/test_block_structured_3d.py::test_c0_multigrid_iterations_do_not_grow |
| 75.0  | tests/test_jax/rom/test_reduced_models.py::test_stokes_with_and_without_supremizers |
| 46.9 capped(>=46.89 s) | tests/test_jax/linear_approximation/test_block_structured_nitsche_vector_elements.py::test_the_solution_approaches_the_c0_container[3-rt-0] |
| 46.8 capped(>=46.77 s) | tests/test_jax/linear_approximation/test_block_structured_nitsche_vector_elements.py::test_the_solution_approaches_the_c0_container[3-rt-1] |
| 45.2 capped(>=45.18 s) | tests/test_jax/linear_approximation/test_block_structured_vector_elements.py::test_the_projection_is_the_single_box[1-rt-blocks1] |
| 45.2 capped(>=45.16 s) | tests/test_jax/linear_approximation/test_block_structured_3d_curved.py::test_nested_curved_refinement_gives_a_working_multigrid |
| 45.1 capped(>=45.09 s) | tests/test_jax/linear_approximation/test_block_structured_block_linearization.py::test_a_galerkin_coarse_level_needs_no_interface_geometry |
| 45.1 capped(>=45.08 s) | tests/test_jax/linear_approximation/test_block_structured_nitsche_vector_elements.py::test_the_hiptmair_cycle_contracts[3-nedelec-0.72] |
| 45.0 capped(>=45.04 s) | tests/test_jax/linear_approximation/test_block_structured_vector_elements.py::test_the_projection_is_the_single_box[0-nedelec-blocks0] |
| 45.0 capped(>=45.03 s) | tests/test_jax/linear_approximation/test_block_structured_vector_elements.py::test_the_solves_are_the_single_box[1-rt-hdiv] |
| 45.0 capped(>=45.02 s) | tests/test_jax/linear_approximation/test_block_structured_3d_curved.py::test_dg_q2_converges_at_order_three_on_the_cylinder |
| 45.0 capped(>=45.02 s) | tests/test_jax/linear_approximation/test_block_structured_3d_curved.py::test_block_multigrid_iterations_stay_bounded_on_the_ball |
| 45.0 capped(>=45.02 s) | tests/test_jax/linear_approximation/test_block_structured_3d_curved.py::test_points_are_located_in_curved_patches |
| 45.0  | tests/test_jax/linear_approximation/test_block_structured_block_linearization.py::test_container_triplets_match_dense_jacobian[Nitsche, |
| 45.0 capped(>=45.02 s) | tests/test_jax/linear_approximation/test_block_structured_mesh.py::test_both_patches_describe_the_same_physical_points |
| 45.0 capped(>=45.02 s) | tests/test_jax/linear_approximation/test_block_structured_nitsche_vector_elements.py::test_the_solution_approaches_the_c0_container[3-nedelec-0] |
| 45.0 capped(>=45.02 s) | tests/test_jax/linear_approximation/test_block_structured_nitsche_vector_elements.py::test_the_glued_trace_jump_vanishes[3-rt-0] |
| 45.0 capped(>=45.02 s) | tests/test_jax/linear_approximation/test_block_structured_nitsche_vector_elements.py::test_without_the_penalty_the_trace_is_not_glued[nedelec] |
| 45.0 capped(>=45.02 s) | tests/test_jax/linear_approximation/test_block_structured_nitsche_vector_elements.py::test_a_non_conforming_interface_converges[nedelec] |
| 45.0 capped(>=45.02 s) | tests/test_jax/linear_approximation/test_block_structured_nitsche_vector_elements.py::test_the_hiptmair_cycle_contracts[2-rt-0.4] |
| 45.0 capped(>=45.02 s) | tests/test_jax/linear_approximation/test_block_structured_scheme.py::test_the_batched_residual_is_the_per_face_loop |
| 45.0 capped(>=45.02 s) | tests/test_jax/linear_approximation/test_block_structured_vector_elements.py::test_the_projection_is_the_single_box[1-nedelec-blocks1] |
| 45.0 capped(>=45.02 s) | tests/test_jax/linear_approximation/test_block_structured_vector_elements.py::test_the_solves_are_the_single_box[0-nedelec-hcurl] |
| 45.0 capped(>=45.02 s) | tests/test_jax/linear_approximation/test_block_structured_vector_elements.py::test_the_solves_are_the_single_box[1-nedelec-hcurl] |
| 45.0 capped(>=45.02 s) | tests/test_jax/linear_approximation/test_block_structured_vector_elements.py::test_unsigned_gluing_is_not_the_single_box |
| 45.0 capped(>=45.01 s) | tests/test_jax/linear_approximation/test_block_structured_3d.py::test_the_laplacian_converges_at_order_p_plus_one[nitsche-1-1.8] |
| 45.0 capped(>=45.01 s) | tests/test_jax/linear_approximation/test_block_structured_nitsche_vector_elements.py::test_the_solves_converge_at_order_k_plus_one[3-rt-0] |
| 45.0 capped(>=45.01 s) | tests/test_jax/linear_approximation/test_block_structured_nitsche_vector_elements.py::test_the_solves_converge_at_order_k_plus_one[3-rt-1] |
| 45.0 capped(>=45.01 s) | tests/test_jax/linear_approximation/test_block_structured_nitsche_vector_elements.py::test_the_solves_converge_at_order_k_plus_one[3-nedelec-0] |
| 45.0 capped(>=45.01 s) | tests/test_jax/linear_approximation/test_block_structured_nitsche_vector_elements.py::test_the_solution_approaches_the_c0_container[3-nedelec-1] |
| 45.0 capped(>=45.01 s) | tests/test_jax/linear_approximation/test_block_structured_nitsche_vector_elements.py::test_the_glued_trace_jump_vanishes[3-rt-1] |
| 45.0 capped(>=45.01 s) | tests/test_jax/linear_approximation/test_block_structured_nitsche_vector_elements.py::test_the_glued_trace_jump_vanishes[3-nedelec-0] |
| 45.0 capped(>=45.01 s) | tests/test_jax/linear_approximation/test_block_structured_nitsche_vector_elements.py::test_the_glued_trace_jump_vanishes[3-nedelec-1] |
| 45.0 capped(>=45.01 s) | tests/test_jax/linear_approximation/test_block_structured_nitsche_vector_elements.py::test_without_the_penalty_the_trace_is_not_glued[rt] |
| 45.0 capped(>=45.01 s) | tests/test_jax/linear_approximation/test_block_structured_nitsche_vector_elements.py::test_a_non_conforming_interface_converges[rt] |
| 45.0 capped(>=45.01 s) | tests/test_jax/linear_approximation/test_block_structured_nitsche_vector_elements.py::test_the_hiptmair_cycle_contracts[2-nedelec-0.4] |
| 45.0 capped(>=45.01 s) | tests/test_jax/linear_approximation/test_block_structured_nitsche_vector_elements.py::test_the_hiptmair_cycle_contracts[3-rt-0.45] |
| 45.0 capped(>=45.01 s) | tests/test_jax/linear_approximation/test_block_structured_scheme.py::test_the_curved_o_grid_disk_is_one_mesh_cut_in_five |
| 45.0 capped(>=45.01 s) | tests/test_jax/linear_approximation/test_block_structured_scheme.py::test_a_curved_patch_bounded_on_all_four_sides_is_one_mesh |
| 45.0 capped(>=45.01 s) | tests/test_jax/linear_approximation/test_block_structured_vector_elements.py::test_the_projection_is_the_single_box[0-rt-blocks0] |
| 45.0 capped(>=45.01 s) | tests/test_jax/linear_approximation/test_block_structured_vector_elements.py::test_the_projection_is_the_single_box[0-rt-blocks1] |
| 45.0 capped(>=45.01 s) | tests/test_jax/linear_approximation/test_block_structured_vector_elements.py::test_the_projection_is_the_single_box[1-rt-blocks0] |
| 45.0 capped(>=45.01 s) | tests/test_jax/linear_approximation/test_block_structured_vector_elements.py::test_the_projection_is_the_single_box[1-nedelec-blocks0] |
| 45.0 capped(>=45.01 s) | tests/test_jax/linear_approximation/test_block_structured_vector_elements.py::test_the_solves_are_the_single_box[0-rt-hdiv] |
| 45.0 capped(>=45.01 s) | tests/test_jax/linear_approximation/test_block_structured_vector_elements.py::test_conformity_across_curved_rotated_patches[0-rt] |
| 45.0 capped(>=45.01 s) | tests/test_jax/linear_approximation/test_block_structured_vector_elements.py::test_conformity_across_curved_rotated_patches[0-nedelec] |
| 45.0 capped(>=45.00 s) | tests/test_jax/linear_approximation/test_block_structured_nitsche_vector_elements.py::test_the_solves_converge_at_order_k_plus_one[3-nedelec-1] |
| 45.0 capped(>=45.00 s) | tests/test_jax/linear_approximation/test_block_structured_vector_elements.py::test_conformity_across_curved_rotated_patches[1-rt] |
| 44.8  | tests/test_jax/rom/test_nonlinear_rom.py::test_accuracy_against_r |
| 42.6  | tests/test_jax/linear_approximation/test_multigrid_maxwell.py::test_a_batch_of_gradients_through_a_two_level_schwarz |
| 42.5  | tests/test_jax/rom/test_nonlinear_rom.py::test_oversampled_and_nonlinear_term_deim |
| 42.3  | tests/test_jax/linear_approximation/test_block_structured_vector_elements.py::test_conformity_across_curved_rotated_patches[1-nedelec] |
| 42.1  | tests/test_jax/linear_approximation/test_block_structured_scheme.py::test_the_patches_group |
| 41.8  | tests/test_jax/linear_approximation/test_block_structured_vector_elements.py::test_the_projection_is_the_single_box[0-nedelec-blocks1] |
| 38.7  | tests/test_jax/linear_approximation/test_block_structured_3d.py::test_the_dg_container_is_the_single_box[blocks1] |
| 38.7  | tests/test_jax/rom/test_reduced_models.py::test_fem_rom_error_decreases_with_r |
| 37.6  | tests/test_jax/rom/test_reduced_models.py::test_dg_assembly_from_pointwise_tangents |
| 35.4  | tests/test_jax/linear_approximation/test_block_structured_block_linearization.py::test_container_residual_comes_with_its_blocks[Nitsche, |
| 33.4  | tests/test_jax/rom/test_reduced_models.py::test_stokes_assembly_and_vmap_in_mu |
| 33.3  | tests/test_jax/linear_approximation/test_block_structured_block_linearization.py::test_a_container_level_hands_its_triplets_to_the_smoothers |
| 32.5  | tests/test_jax/linear_approximation/test_block_structured_3d.py::test_the_dg_container_is_the_single_box[blocks0] |
| 28.0  | tests/test_jax/linear_approximation/test_block_structured_scheme.py::test_a_zero_boundary_scale_is_not_registering_the_condition[True] |
| 26.3  | tests/test_jax/rom/test_reduced_models.py::test_fem_assembly_from_pointwise_tangents |
| 24.4  | tests/test_jax/linear_approximation/test_block_structured_3d.py::test_the_laplacian_converges_at_order_p_plus_one[c0-2-2.6] |
| 22.9 capped(>=22.87 s) | tests/test_jax/linear_approximation/test_gk_products_options.py::test_schwarz_through_the_frame_product[None-30] |
| 22.3  | tests/test_jax/linear_approximation/test_block_structured_3d.py::test_locate_finds_the_patch_and_the_cell |
| 22.1  | tests/test_jax/linear_approximation/test_block_structured_nitsche_vector_elements.py::test_the_solves_converge_at_order_k_plus_one[2-nedelec-1] |
| 22.0  | tests/test_jax/linear_approximation/test_block_schur_spaces.py::test_preconditioned_stokes_iterations_are_flat_in_h |
| 21.9  | tests/test_jax/linear_approximation/test_block_structured_3d.py::test_the_laplacian_converges_at_order_p_plus_one[c0-1-1.8] |
| 21.0 capped(>=20.96 s) | tests/test_jax/linear_approximation/test_point_location.py::test_the_preimage_comes_back_with_the_cell |
| 20.7 capped(>=20.70 s) | tests/test_jax/linear_approximation/test_differentiable_geometry.py::test_the_derivative_matches_finite_differences |
| 20.6 capped(>=20.61 s) | tests/test_jax/linear_approximation/test_gmsh_io.py::test_the_laplacian_converges_at_order_p_plus_one[cylinder-dg-1] |
| 20.5 capped(>=20.52 s) | tests/test_jax/linear_approximation/test_point_location.py::test_a_point_outside_the_mesh_is_reported_not_invented |
| 20.4 capped(>=20.42 s) | tests/test_jax/linear_approximation/test_gk_products_options.py::test_multigrid_and_schwarz_through_the_disk_product |
| 20.1 capped(>=20.14 s) | tests/test_jax/linear_approximation/test_gmsh_io.py::test_the_laplacian_converges_at_order_p_plus_one[disk-dg-2] |
| 20.1  | tests/test_jax/linear_approximation/test_multigrid_refresh.py::test_every_smoother_refreshes_to_a_fresh_set_up[h(div) |
| 20.1 capped(>=20.08 s) | tests/test_jax/linear_approximation/test_helmholtz_csl.py::test_bad_arguments |
| 20.1 capped(>=20.08 s) | tests/test_jax/linear_approximation/test_multigrid_block_linearization.py::test_relinearise_reassembles_the_blocks |
| 20.1 capped(>=20.07 s) | tests/test_jax/linear_approximation/test_multigrid_3d_unstructured_and_blocks.py::test_block_order_one_cycle[nedelec] |
| 20.1  | tests/test_jax/linear_approximation/test_multigrid_refresh.py::test_every_smoother_refreshes_to_a_fresh_set_up[b-spline |
| 20.1 capped(>=20.05 s) | tests/test_jax/linear_approximation/test_patch_fast_diagonalisation.py::test_mg_counts_drop_against_the_cell_closures[hb1-3-6] |
| 20.0  | tests/test_jax/linear_approximation/test_multigrid_refresh.py::test_every_smoother_refreshes_to_a_fresh_set_up[dg |
| 20.0 capped(>=20.04 s) | tests/test_jax/linear_approximation/test_multigrid_dg.py::test_the_dg_transfer_matches_the_oracle[1] |
| 20.0 capped(>=20.03 s) | tests/test_jax/linear_approximation/test_point_location.py::test_it_agrees_with_the_brute_force_it_replaces |
| 20.0  | tests/test_jax/linear_approximation/test_multigrid_refresh.py::test_every_smoother_refreshes_to_a_fresh_set_up[schwarz |
| 20.0 capped(>=20.02 s) | tests/test_jax/linear_approximation/test_point_location.py::test_every_point_lands_in_the_cell_it_came_from[greedy] |
| 20.0 capped(>=20.02 s) | tests/test_jax/linear_approximation/test_point_location.py::test_vmap_gives_what_the_single_calls_give |

## What was done (all lock-free; most edits NOT yet re-run, see below)

| file | change | classification |
|---|---|---|
| rom/test_reduced_models.py | rank study 1,2,4,8 -> 1,8 (FEM and DG) | shrink + study moved to `rom_convergence` |
| rom/test_nonlinear_rom.py | sample sizes (6,12,24) -> (6,24), ranks (2,4,8) -> (2,8), DG mesh 4x4 -> 3x3 | shrink + moved |
| linear_approximation/test_block_structured_3d.py | convergence test removed (benchmark `geometries_3d` rows 5-6); non-conforming, B-spline tests on a 4-patch box (was 8); MG tests on 2 levels at 2 cells/patch (was 3 levels at 4); DG single-box test only for 2x2x2; locate at 2 cells | move / shrink |
| linear_approximation/test_block_structured_3d_curved.py | two convergence tests removed (benchmark `geometries_3d` rows 7-8); MG at 2 levels; nested MG 2 levels; locate smaller | move / shrink |
| linear_approximation/test_block_structured_nitsche_vector_elements.py | 24 convergence/gap/jump tests (two-level, 8 cases) -> 2 one-level tests + one-level negative control and non-conforming check; Hiptmair cycle drops 3D RT | shrink (orders not yet a benchmark) |
| linear_approximation/test_block_structured_vector_elements.py | box cut 2x1x1 dropped; solves, curved conformity, 2D projection at order 1 only | shrink |
| linear_approximation/test_gmsh_io.py | order 2 rates dropped (fem/dg convergence families) | move |
| linear_approximation/test_multigrid_vector_element.py | n_coarse 4 and n_cells 8 dropped | shrink |

Not re-run after the edits (the lock was taken back by the ASP agent): the new thresholds are the former ones or unprobed (3d MG bounds at 2 levels / 2 cells; non-conforming Nitsche error < 0.05 from a probe 0.013 / 0.016, gap < 0.2 error from probes 0.077 / 0.041). The files collect (162 tests) and pass ruff. Run them before relying on them:
`pytest tests/test_jax/rom tests/test_jax/linear_approximation/test_block_structured_*.py tests/test_jax/linear_approximation/test_gmsh_io.py tests/test_jax/linear_approximation/test_multigrid_vector_element.py -n 0`.
Benchmarks (`make run_test` of `rom_convergence` and `geometries_3d`) were only import-checked.

## Validation of the edits (2026-11-18)

The command above, `-n 2` on a lightly loaded machine (load 2.5): 113 passed in 72 s, slowest
test 8.5 s (`test_without_the_penalty_the_trace_is_not_glued`). Benchmarks still only
import-checked.

## Re-measure and global lever (2026-11-18, second pass)

The per-file table and the top-100 list above are from the 2026-11-14 sweep and are
STALE: the commits since (`36a6d41ed`, `3f0ee30b2`: every test over 5-10 s moved to
`benchmarks/slow_tests` as `bench_*`; `e57734232`, `09796830e`, `caa6e6657`: cuts by
reading) already handled items 1-3 and 5 of the list below. Re-measured the whole of
tests/test_jax in 9 chunks (fresh process each, `-n 2 --dist loadfile`, cold cache
`SCIMBA_DISABLE_JAX_CACHE=1`, 60 s per-test cap never hit, machine shared with two other
agents, load 8-15): 4657 tests, all green.

| area | wall before (s) | wall after XLA level 0 (s) |
|---|---|---|
| linear_approximation (5 chunks, 1480 tests) | 637 | 599 |
| nonlinear_approximation (1449) | 175 | 143 |
| rom, dev_guides, splines, plots (136) | 69 | 66 |
| domains, mapping, neural_operator, ode_approx, physical_models, utils, top-level (1387) | 212 | 159 |
| **total test_jax** | **1187** | **1052** |
| summed test time (junit, same 4650 tests) | 2257 | 1970 |

The suite is flat: slowest test 10 s, no file above 36 s of summed time. The files
named in items 1-3 and 5 now take (summed, seconds, cold): block_structured_scheme 4.2,
block_structured_block_linearization 4.9, block_structured_mesh 9.4, point_location 10.2,
multigrid_refresh 9.0, multigrid_3d_unstructured_and_blocks 3.5, multigrid_block_linearization
2.1, multigrid_maxwell 9.4, gk_products_options 11.5, pre_computation 6.0,
optimizers/test_dsgnar 27.0, spline_auxiliary_space 36.7, spline_derham_multipatch 25.3,
spline_hodge 13.1, spline_derham_patch 14.7, strips_container 2.8. Nothing left there
that a size cut would divide again; most remaining time is first-compile of a few
programs per test.

Top files now (summed s, before -> after level 0): spline_auxiliary_space 36.7 -> 35.9
(four cold compile-count guards, `jax.clear_caches()` by design), sum_factorisation 33.0
-> 31.1, galerkin_coarse_blocks 24.4, spline_derham_multipatch 25.3 -> 23.5, schwarz 26.7
-> 23.2, spline_interface_check 23.3, dsgnar 27.0 -> 19.4, spectral_adapters 24.9 -> 18.6.
Top tests: nitsche_vector_elements `test_without_the_penalty_the_trace_is_not_glued` 10 s
(two one-cell solves, compile bound), the ASP compile-count guards 7-9 s each,
traced_singular_points `test_the_guard_refuses_a_too_small_pattern_and_an_open_pole` 8 s
(three traced extractions).

### Global lever: XLA CPU optimisation level 0 (item 4), adopted

Probe on six compile-bound files (spline_auxiliary_space, sum_factorisation, schwarz,
galerkin_coarse_blocks, dsgnar, spectral_adapters; 163 tests, `-n 2`, cold), alternated:
default level 107 s and 115 s, `--xla_backend_optimization_level=0` 82 s and 85 s (-25 %),
level 0 plus `--xla_llvm_disable_expensive_passes=true` 98 s (no better). Whole suite:
-11 % wall, -13 % summed (table above); no test got slower beyond noise (largest +2.9 s).
Set in `tests/test_jax/conftest.py` (`_cheap_cpu_compiles`, before `import jax`): skipped
when a CUDA / ROCm plugin is installed (not measured on GPU), when XLA_FLAGS already sets
a level, or with `SCIMBA_TEST_XLA_OPT_LEVEL=default`. One test relied on bit equality
across two compilations: `test_adapter_families.py::test_no_adapter_scanned_mlp_is_unchanged`
(scan against eager loop) gives 1.4e-17 at level 0; now `< 1e-14`, commented.

### Small fixes

- `ode_approx/test_grid_state_field.py::test_gradient_through_an_rk4_step_matches_finite_differences`:
  the loss jitted (eager, the FNO step compiled op by op three times): 5.7 -> 3.3 s cold.

### test_common and test_torch (item 6)

Run separately as the CI does (`-n 2`): test_torch 1892 tests in 19 s (slowest 0.8 s,
`test_SeparatedNNxSpace.py::test_jacobian`), test_common 752 tests in 23 s (slowest 2.1 s,
`test_custom_rules.py::test_custom_rule_closing_over_constants_built_under_grad`). Nothing
to do. ⚠ Run in ONE session (`pytest tests/test_common tests/test_torch`), 78 torch tests
fail with `TypeError: len() of a 0-d tensor` (backend state left by test_common); the CI
runs them in separate sessions, so it does not see it.

### Not done

- No more tests moved to benchmarks: nothing above 10 s remains in the pipeline.
- The TODO of the nitsche vector-element orders (no `geometries_3d` row yet) stays open.
- GPU effect of the XLA level not measured (the conftest skips it there).

## Remaining to reach 4-5x (ranked) (as of 2026-11-14; items 1-3, 5 done since, 4 adopted, 6 measured)

1. The block_structured family (3D, vector elements, scheme, linearization): ~4500 s capped in the sweep. Compile bound; fewer/more shared containers (module fixtures), 2D instead of 3D where the property is dimension independent.
2. test_point_location, test_multigrid_refresh (2.8 GB), test_multigrid_vector_element, test_multigrid_3d_unstructured_and_blocks, test_multigrid_block_linearization, test_multigrid_maxwell, test_gk_products_options, test_gmsh_io, test_pre_computation: 100-200 s each in the sweep.
3. dsgnar 40 s.
4. A global lever to try: XLA CPU optimisation level for the tests (`XLA_FLAGS=--xla_backend_optimization_level=0`), the suite being compile bound; probe prepared, never run.
5. Spline de Rham multipatch / patch tests (convergence, MG counts): proposal, left untouched because the ASP agent works on that family: keep the two coarse levels, move p = 3, 5 and 3-level counts into the `spline_derham_preconditioners` family (probed: ogrid p = 2 rates at 2 -> 4 are 3.24 / 2.31 / 2.26, annulus hdiv 2.06, T-junction graded h1 p = 3 at 4 -> 8 is 2.84).
6. test_torch and test_common: not measured.
