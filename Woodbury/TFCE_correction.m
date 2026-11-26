base_dir = 'base/dir';
res_dir = fullfile(base_dir, 'Results'); %from subject level

for ToP = 1:2
    ToP_str = {'Tool', 'Place'};
    for sub = 1:22
        brain_mask = sprintf('%s/preprocessing/sub-%02d/sub-%02d_task-01ep2dboldprftools_space-MNI152NLin2009cAsym_res-2_desc-brain_mask.nii.gz', base_dir,sub,sub);
        spm_file = sprintf('%s/Univariate/sub-%02d/1stAnalysis/SPM.mat',base_dir,sub);
           
        %P_value nifti that is used as a template for the right amount of samples
        ds_spm = cosmo_remove_useless_data(cosmo_fmri_dataset(spm_file, 'mask', brain_mask));
        ds_spm.sa = [];
        ds_spm.sa.chunks = 1;
        ds_spm.sa.targets = 1;
        ds_spm.samples(2:72,:) = [];
        ds_p_logic = ds_spm;
        ds_p_logic.samples(1,:) = logical(ds_spm.samples);
        load(sprintf('%s/%s/sub-%02d/results_%s_sub%d.mat',res_dir, ToP_str{ToP}, sub,ToP_str{ToP},sub))
        samples = searchlight_result - perm_score_all;

        sub_ds = ds_spm;
        sub_ds.samples = samples;
        all_ds{sub} = sub_ds;
        disp(sub)
    
    end
    
    
    [~, ds_intersect] = cosmo_mask_dim_intersect(all_ds);
    ds_stacked = cosmo_stack(ds_intersect);
    ds_stacked.sa.chunks = (1:22)';
    ds_stacked.sa.targets = ones(22,1);
    
    cluster_nbrhood = cosmo_cluster_neighborhood(ds_stacked,'fmri',3); % The cluster is all contiguous voxels 

    disp('Montecarlo cluster correction m0')
    opt = struct();
    opt.niter = 10000;      
    opt.h0_mean = 0;       
    opt.cluster_stat = 'tfce'; % Explicitly ensure TFCE is used
    opt.nproc = 10;

    %13.3. Perform the Montercarlo Cluster Correction
    tfce_z_map_m0 = cosmo_montecarlo_cluster_stat(ds_stacked, cluster_nbrhood, opt);
    cosmo_map2fmri(tfce_z_map_m0, sprintf('%s/%s/tfce10000_z-vals_%s.nii', res_dir, ToP_str{ToP},ToP_str{ToP}))
    
   
end
