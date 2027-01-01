LOG2_NB_IT = 11
LOG2_NB_IT_M_NG = 9
LOG2_NB_IT_MF_NG = 9
NB_RUN = 2
NB_RUN_TEST = 2
ALL_OPTIMIZERS="[\"Adam\", \"L-BFGS\", \"SS-BFGS\", \"SS-Broyden\", \"ENG\", \"ANaGRAM\", \"MFENG\"]"
TEST_OPTIMIZERS="[\"Adam\", \"ENG\"]"
THREE_OPTIMIZERS="[\"Adam\", \"SS-BFGS\", \"ENG\"]"
NOT_NG_OPTIMIZERS="[\"Adam\", \"L-BFGS\", \"SS-BFGS\", \"SS-Broyden\"]"
M_NG_OPTIMIZERS="[\"ENG\", \"ANaGRAM\"]"
MF_NG_OPTIMIZERS="[\"MFENG\"]"

NET_GRID_ENG="[optimizer=[ENG], network=[MLP, ResNet, PirateNet]]"
NET_GRID_ADAM="[optimizer=[Adam], network=[MLP, ResNet, PirateNet]]"

OPTS=--no-display --no-timeout --no-plot

DATASET_HS="laplacian_2d_square_weak_bc[hidden_layer_sizes=[[8], [16], [32], [8, 8], [16, 16], [32, 32]], n_colloc=[100, 1000, 10000]]"
DATASET_HS_TEST="laplacian_2d_square_weak_bc[hidden_layer_sizes=[[8], [16]], n_colloc=[100, 1000]]"

all: run

# What `benchopt clean .` removes (results, benchopt's SLURM logs, joblib
# cache), without needing benchopt, i.e. an activated environment.
clean:
	rm -rf outputs benchopt_run __cache__

run: run_laplacian_2d run_laplacian_4d run_bi_material_electrostatic run_heat_1d run_malthus run_laplacian_2d_disk_parametric run_linearized_euler_1d
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

run_laplacian_2d:
	benchopt run . -s "PINN"${NOT_NG_OPTIMIZERS} -d laplacian_2d_square_weak_bc -n ${LOG2_NB_IT} -r ${NB_RUN} ${OPTS}
	benchopt run . -s "PINN"${M_NG_OPTIMIZERS} -d laplacian_2d_square_weak_bc -n ${LOG2_NB_IT_M_NG} -r ${NB_RUN} ${OPTS}
	benchopt run . -s "PINN"${MF_NG_OPTIMIZERS} -d laplacian_2d_square_weak_bc -n ${LOG2_NB_IT_MF_NG} -r ${NB_RUN} ${OPTS}

run_laplacian_2d_hs:
	#benchopt run . -s "PINN"${NOT_NG_OPTIMIZERS} -d ${DATASET_HS} -n ${LOG2_NB_IT} -r ${NB_RUN} ${OPTS}
	benchopt run . -s "PINN"${M_NG_OPTIMIZERS} -d ${DATASET_HS} -n ${LOG2_NB_IT_M_NG} -r ${NB_RUN} ${OPTS}
	#benchopt run . -s "PINN"${MF_NG_OPTIMIZERS} -d ${DATASET_HS} -n ${LOG2_NB_IT_MF_NG} -r ${NB_RUN} ${OPTS}

run_laplacian_4d:
	benchopt run . -s "PINN"${NOT_NG_OPTIMIZERS} -d laplacian_4d_hypercube_strong_bc -n ${LOG2_NB_IT} -r ${NB_RUN} ${OPTS}
	benchopt run . -s "PINN"${M_NG_OPTIMIZERS} -d laplacian_4d_hypercube_strong_bc -n ${LOG2_NB_IT_M_NG} -r ${NB_RUN} ${OPTS}
	benchopt run . -s "PINN"${MF_NG_OPTIMIZERS} -d laplacian_4d_hypercube_strong_bc -n ${LOG2_NB_IT_MF_NG} -r ${NB_RUN} ${OPTS}

run_bi_material_electrostatic:
	benchopt run . -s "PINN[\"Adam\", \"SS-BFGS\"]" -d bi_material_electrostatic -n 11 -r ${NB_RUN} ${OPTS}
	benchopt run . -s "PINN[\"ENG\", \"ANaGRAM\"]" -d bi_material_electrostatic -n 10 -r ${NB_RUN} ${OPTS}

run_heat_1d:
	benchopt run . -s "PINN[\"Adam\", \"SS-BFGS\"]" -d heat_1d -n ${LOG2_NB_IT} -r ${NB_RUN} ${OPTS}
	benchopt run . -s "PINN[\"ENG\", \"ANaGRAM\"]" -d heat_1d -n ${LOG2_NB_IT_M_NG} -r ${NB_RUN} ${OPTS}

run_laplacian_2d_disk_parametric:
	benchopt run . -s "PINN-net"${NET_GRID_ADAM} -d laplacian_2d_disk_parametric -n ${LOG2_NB_IT} -r ${NB_RUN} ${OPTS}
	benchopt run . -s "PINN-net"${NET_GRID_ENG} -d laplacian_2d_disk_parametric -n ${LOG2_NB_IT_M_NG} -r ${NB_RUN} ${OPTS}

run_linearized_euler_1d:
	benchopt run . -s "PINN-net"${NET_GRID_ADAM} -d linearized_euler_1d -n ${LOG2_NB_IT} -r ${NB_RUN} ${OPTS}
	benchopt run . -s "PINN-net"${NET_GRID_ENG} -d linearized_euler_1d -n ${LOG2_NB_IT_M_NG} -r ${NB_RUN} ${OPTS}

run_malthus:
	benchopt run . -s "PINN[\"SS-BFGS\"]" -d malthus -n ${LOG2_NB_IT} -r ${NB_RUN} ${OPTS}
	benchopt run . -s "PINN"${M_NG_OPTIMIZERS} -d malthus -n ${LOG2_NB_IT_M_NG} -r ${NB_RUN} ${OPTS}
	benchopt run . -s "PINN"${MF_NG_OPTIMIZERS} -d malthus -n ${LOG2_NB_IT_MF_NG} -r ${NB_RUN} ${OPTS}

run_test: run_test_laplacian_2d run_test_bi_material_electrostatic run_test_heat_1d run_test_linearized_euler_1d
	rm -f outputs/merged_results*.parquet
	benchopt merge --keep last

run_test_laplacian_2d:
	benchopt run . -s "PINN[\"Adam\"]" -d laplacian_2d_square_weak_bc -n 6 -r ${NB_RUN_TEST} ${OPTS}
	benchopt run . -s "PINN[\"ENG\"]" -d laplacian_2d_square_weak_bc -n 5 -r ${NB_RUN_TEST} ${OPTS}


run_test_laplacian_2d_hs:
	#benchopt run . -s "PINN[\"Adam\"]" -d ${DATASET_HS_TEST} -n 6 -r ${NB_RUN_TEST} ${OPTS}
	benchopt run . -s "PINN[\"ENG\", \"ANaGRAM\"]" -d ${DATASET_HS_TEST} -n 5 -r ${NB_RUN_TEST} ${OPTS}

run_test_laplacian_4d:
	benchopt run . -s "PINN[\"Adam\"]" -d laplacian_4d_hypercube_strong_bc -n 6 -r ${NB_RUN_TEST} ${OPTS}
	benchopt run . -s "PINN[\"ENG\"]" -d laplacian_4d_hypercube_strong_bc -n 5 -r ${NB_RUN_TEST} ${OPTS}

run_test_bi_material_electrostatic:
	benchopt run . -s "PINN[\"Adam\", \"SS-BFGS\"]" -d bi_material_electrostatic -n 6 -r ${NB_RUN_TEST} ${OPTS}
	benchopt run . -s "PINN[\"ENG\", \"ANaGRAM\"]" -d bi_material_electrostatic -n 5 -r ${NB_RUN_TEST} ${OPTS}

run_test_heat_1d:
	benchopt run . -s "PINN[\"Adam\", \"SS-BFGS\"]" -d heat_1d -n 6 -r ${NB_RUN_TEST} ${OPTS}
	benchopt run . -s "PINN[\"ENG\"]" -d heat_1d -n 5 -r ${NB_RUN_TEST} ${OPTS}

run_test_laplacian_2d_disk_parametric:
	benchopt run . -s "PINN-net"${NET_GRID_ENG} -d laplacian_2d_disk_parametric -n 5 -r ${NB_RUN_TEST} ${OPTS}

run_test_linearized_euler_1d:
	benchopt run . -s "PINN-net"${NET_GRID_ENG} -d linearized_euler_1d -n 5 -r ${NB_RUN_TEST} ${OPTS}

run_test_malthus:
	benchopt run . -s "PINN[\"SS-BFGS\"]" -d malthus -n 6 -r ${NB_RUN_TEST} ${OPTS}
	benchopt run . -s "PINN[\"ENG\", \"ANaGRAM\"]" -d malthus -n 5 -r ${NB_RUN_TEST} ${OPTS}
	benchopt run . -s "PINN[\"MFENG\"]" -d malthus -n 5 -r ${NB_RUN_TEST} ${OPTS}
