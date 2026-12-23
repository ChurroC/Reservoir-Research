
This is still working on same ideas as [26_09_22_benchmark_mem_cap](../26_09_22_benchmark_mem_cap/26_09_22_benchmark_mem_cap.md) and [Reservoir Computing Benchmarks - Wringe et al. (2024)](../../../vault/literature/Reservoir%20Computing%20Benchmarks%20-%20Wringe%20et%20al.%20(2024).md) except now I'm implementing bayesian optimization with the HPC to try to get results that are hopefully optimized for the benchmarks and not a specific task.

All here I don't have my plots in the proper order yet. So I'm doing it manually right now.

## `0_simplified_all_mem_cap.ipynb`
- Fixed up some spring issues
- And have more accurate capacity results
- **Plots:**
    - **0_echo_state_mem_cap.png**![0_echo_state_mem_cap.png](./plots/0_echo_state_mem_cap.png)
        - Total mem cap of echo state
    - **0_order_spring_mem_cap.png**![0_order_spring_mem_cap.png](./plots/0_order_spring_mem_cap.png)
        - Total mem cap of ordered spring
    - **0_all_point_order_spring_mem_cap.png**![0_all_point_order_spring_mem_cap.png](./plots/0_all_point_order_spring_mem_cap.png)
        - All values of MC of ordered spring trying to show data and the variation between trials
    - **0_disorder_spring_mem_cap.png**![0_disorder_spring_mem_cap.png](./plots/0_disorder_spring_mem_cap.png)
        - Total mem cap of disordered spring
    - **0_all_point_disorder_spring_mem_cap.png**![0_all_point_disorder_spring_mem_cap.png](./plots/0_all_point_disorder_spring_mem_cap.png)
        - All values of MC of disordered spring

## `1_spring_bayesian_mem_cap.ipynb`
- Here just did bayesian work as an example before going to the HPC
- **Plots:**
    - **1_ordered_spring_1_min_bayesian.png**![1_ordered_spring_1_min_bayesian.png](./plots/1_ordered_spring_1_min_bayesian.png)
        - Ordered springs 1 minute bayesian test
    - **1_disordered_spring_1_min_bayesian.png**![1_disordered_spring_1_min_bayesian.png](./plots/1_disordered_spring_1_min_bayesian.png)
        - Disordered springs 1 minute bayesian test
    - **1_ordered_spring_1_min_bayesian_just_lin_nonline.png**![1_ordered_spring_1_min_bayesian_just_lin_nonline.png](./plots/1_ordered_spring_1_min_bayesian_just_lin_nonline.png)
        - Ordered springs 1 minute bayesian test but split into Lin and Nonlin outputs
	- **1_disordered_spring_1_min_bayesian_just_lin_nonline.png**![1_disordered_spring_1_min_bayesian_just_lin_nonline.png](./plots/1_disordered_spring_1_min_bayesian_just_lin_nonline.png)
        - Disordered springs 1 minute bayesian test but split into Lin and Nonlin outputs

## `2_bayesian_mem_cap_order`
- Just the HPC code to run the bayesian ordered example from [`1_spring_bayesian_mem_cap.ipynb`](#`1_spring_bayesian_mem_cap.ipynb`)


## `3_bayesian_mem_cap_disorder`
- Just the HPC code to run the bayesian disordered example from [`1_spring_bayesian_mem_cap.ipynb`](#`1_spring_bayesian_mem_cap.ipynb`)


## `4_analayze_both_mem_cap.ipynb`
- Analyze the bayesian HPC but first couple plots are kinda annoying since the pareto front displays it better
- The pareto front show how for linear there is an optimal both and for disorder there is a spot where both are not maxmimized
- **Plots:
    - **4_ordered_spring_top_MC.png**![4_ordered_spring_top_MC.png](./plots/4_ordered_spring_top_MC.png)
        - Ordered springs top MC results
    - **4_ordered_spring_top_linear_MC.png**![4_ordered_spring_top_linear_MC.png](./plots/4_ordered_spring_top_linear_MC.png)
        - Ordered springs top linear MC results
    - **4_ordered_spring_top_nonlin_MC.png**![4_ordered_spring_top_nonlin_MC.png](./plots/4_ordered_spring_top_nonlin_MC.png)
        - Ordered springs top nonlinear MC results
    - **4_disordered_spring_top_MC.png**![4_disordered_spring_top_MC.png](./plots/4_disordered_spring_top_MC.png)
        - Disordered springs top MC results
    - **4_disordered_spring_top_linear_MC.png**![4_disordered_spring_top_linear_MC.png](./plots/4_disordered_spring_top_linear_MC.png)
        - Disordered springs top linear MC results
    - **4_disordered_spring_top_nonlin_MC.png**![4_disordered_spring_top_nonlin_MC.png](./plots/4_disordered_spring_top_nonlin_MC.png)
        - Disordered springs top nonlinear MC results
    - **4_ordered_pareto_front.png**![4_ordered_pareto_front.png](./plots/4_ordered_pareto_front.png)
        - Ordered pareto front
    - **4_ordered_top_all_mc_details.png**![4_ordered_top_all_mc_details.png](./plots/4_ordered_top_all_mc_details.png)
        - Ordered top MC
    - **4_disordered_pareto_front.png**![4_disordered_pareto_front.png](./plots/4_disordered_pareto_front.png)
        - Disordered pareto front
    - **4_disordered_top_all_nonlin_mc_details.png**![4_disordered_top_all_nonlin_mc_details.png](./plots/4_disordered_top_all_nonlin_mc_details.png)
        - Disordered top nonlin MC


rclone copy "remote:Notability_Folder" "./vault/wnotes/pdfs" --update
rsync -avu --include="*/" --include="*.pdf" --exclude="*" ~/Library/CloudStorage/GoogleDrive-*/My*/research/Disorder*/wnotes/ideas/ /Users/churroc/Personal/code/disorder_reservoir_research/vault/wnotes/pdfs

~/Library/CloudStorage/GoogleDrive-*/My*/research/Disorder*/wnotes