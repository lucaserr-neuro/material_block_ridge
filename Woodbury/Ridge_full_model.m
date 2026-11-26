    

n_runs = 8;
n_searchlight_voxels = 50;
lambda = 1;
npermutations = 10000;%10000;
measure = 'correlation';
base_dir = '/media/proactionworkstation2/DATA/LUCA';
norm = 1; %Whether to zscore samples or not
for s = 1:22
    
    for tp = 1:2 % tools & Places

        tp_s = {'Tool', 'Place'};

            spm_file = sprintf('%s/Univariate/FAST/sub-%02d/1stAnalysis/SPM.mat',base_dir,s);
            
            % load data
            tool_mask = sprintf('%s/Regression/ROIs/Sub_masks/sub-%02d/Tools_5mm_resampled.nii', base_dir, s); %Tool mask
            place_mask = sprintf('%s/Regression/ROIs/Sub_masks/sub-%02d/Place_5mm_resampled.nii', base_dir, s); %Places mask
            brain_mask =  sprintf('%s/fmriprep/sub-%02d/func/sub-%02d_task-01ep2dboldprftools_space-MNI152NLin2009cAsym_res-2_desc-brain_mask.nii.gz', base_dir,s,s);
            
            if tp == 1
                target_mask = tool_mask;
            elseif tp == 2
                target_mask = place_mask;
            end
            
            ds = cosmo_fmri_dataset(spm_file,'mask',brain_mask);
            ds = cosmo_remove_useless_data(ds);
            ds_target = cosmo_fmri_dataset(spm_file,'mask',target_mask);
            
            fprintf('whole brain: %d x %d, tool ROI: %d x %d\n', ...
                size(ds.samples,1),size(ds.samples,2), ...
                size(ds_target.samples,1),size(ds_target.samples,2));
            
           % % condition masks
            %
            % SPM condition order: material=4, colour=2, shape=6, text=7, tool=8
            % each condition appears once per run -> 8 samples per mask
            
            material_con = logical(repmat([0 0 0 1 0 0 0 0 0],1,n_runs)');
            colour_con   = logical(repmat([0 1 0 0 0 0 0 0 0],1,n_runs)');
            shape_con    = logical(repmat([0 0 0 0 0 1 0 0 0],1,n_runs)');
            texture_con     = logical(repmat([0 0 0 0 0 0 1 0 0],1,n_runs)');
            face_con     = logical(repmat([0 0 1 0 0 0 0 0 0],1,n_runs)');
            tool_con     = logical(repmat([0 0 0 0 0 0 0 1 0],1,n_runs)'); 
            place_con     = logical(repmat([0 0 0 0 1 0 0 0 0],1,n_runs)');
        
            if tp == 1
                target_con = tool_con;
            elseif tp == 2
                target_con = place_con;
            end

            data_target_ROI = ds_target.samples(target_con,:) - ds_target.samples(face_con,:);

            if norm == 1
                data_target_ROI = zscore(double(data_target_ROI), 0, 2);
            end
            labels_group = 1:n_runs;
            fprintf('Running sub %d, for %s', s, tp_s{tp})
            % searchlight neighborhood
            nbrhood = cosmo_spherical_neighborhood(ds,'count',n_searchlight_voxels);
            ncenters = numel(nbrhood.neighbors);
            
            
            % precomputing source data (material|colour|shape|text) for every sphere
            sphere_data = cell(ncenters,1);
            sphere_feature_indices = cell(ncenters,1);
            
            tic;
            for isphere = 1:ncenters
        
                voxels = nbrhood.neighbors{isphere};
                sphere_samples = ds.samples(:,voxels);
                
                %Now all samples are desirec
                material_samples = sphere_samples(material_con,:);
                colour_samples   = sphere_samples(colour_con,:);
                texture_samples     = sphere_samples(texture_con,:);
                shape_samples     = sphere_samples(shape_con,:);
                
                
                sphere_data{isphere} = single([material_samples,colour_samples,texture_samples, shape_samples]);

                
                 nvox = size(material_samples,2);

                 if norm == 1
                
                    sphere_data{isphere} = [zscore(sphere_data{isphere}(:, 1:nvox), 0, 2),...
                    zscore(sphere_data{isphere}(:, nvox+1:2*nvox), 0, 2), ...
                    zscore(sphere_data{isphere}(:, 2*nvox+1:3*nvox), 0, 2), ...
                    zscore(sphere_data{isphere}(:, 3*nvox+1:4*nvox), 0, 2)];
                end
               

                 sphere_feature_indices{isphere} = struct( ...
                            'material',1:nvox,'colour',nvox+(1:nvox), ...
                            'texture',2*nvox+(1:nvox),'shape',3*nvox+(1:nvox));
            
               
            end
            fprintf('\nprecompute: %.2f s\n',toc);
            
            assert(size(sphere_data{1},1) == size(data_target_ROI,1), ...
                'source/target run count mismatch');
            
        
        searchlight_result = NaN(1,ncenters);
        searchlight_run_correlations = NaN(ncenters,n_runs);
        p_values = NaN(1,ncenters);
        
        % Start parallel pool
        if isempty(gcp('nocreate'))
            parpool(180);   % adjust to your RAM/CPU
        end
       perm_score_all = NaN(1,ncenters);

        parfor isphere = 1:ncenters  
            B = 4;
            all_perms = perms(1:B);
            derang = all_perms(all(all_perms ~= (1:B), 2), :);   % 9 derangements
            % Source data
            data_source = sphere_data{isphere};
            fi = sphere_feature_indices{isphere};
            blocks = {fi.material, fi.colour, fi.texture, fi.shape};
            dprecomp = precompute_sphere_ridge_dual_blocks(data_source, blocks, data_target_ROI, lambda);
              [observed_score, run_correlations] = predict_ROI_dual_blockperm( ...
            dprecomp, repmat(1:B, n_runs, 1), measure);
            
            n_exceed = 0;
            stream = RandStream('Threefry','Seed',12345 + isphere);
            perm_score_nperm = NaN(1,npermutations);
            for iperm = 1:npermutations
                
                fold_perm = derang(randi(stream, size(derang,1), n_runs, 1), :);
                perm_score = predict_ROI_dual_blockperm(dprecomp, fold_perm, measure);
                if perm_score >= observed_score
                    n_exceed = n_exceed + 1;
                end
                perm_score_nperm(iperm) = perm_score;
            end
            
            perm_score_all(isphere) = mean(perm_score_nperm);
            % Store results
            searchlight_result(isphere) = observed_score;
            searchlight_run_correlations(isphere,:) = ...
                run_correlations';
        
          if isnan(observed_score)
                p_values(isphere) = NaN;
          else
                p_values(isphere) = (n_exceed + 1)/(npermutations + 1);
          end
        
        end
        
            out_dir = sprintf('%s/Regression/Results/z-scored_10000-perm/%s/sub-%02d/',base_dir, tp_s{tp}, s);
    if ~exist(out_dir, 'dir')
        mkdir(out_dir);
    end
    
    % one save with everything (the separate p-values_*.mat save is now redundant)
    save(sprintf('%s/results_%s_sub%d.mat', out_dir, tp_s{tp}, s), ...
         'searchlight_result','searchlight_run_correlations','p_values', 'perm_score_all')
    
    % template dataset with the right dimensions for writing maps
    ds_b = cosmo_fmri_dataset(sprintf('%s/Univariate/FAST/sub-%02d/1stAnalysis/beta_0001.nii',base_dir,s),'mask',brain_mask);
    ds_b = cosmo_remove_useless_data(ds_b);
    
    % -log10(p) map
    P_val_ds = ds_b;
    P_val_ds.samples = -log10(p_values);
    cosmo_map2fmri(P_val_ds, sprintf('%s/log-p_%s_sub%d.nii', out_dir, tp_s{tp}, s))
    
    % observed correlation map
    R_ds = ds_b;
    R_ds.samples = searchlight_result;
    cosmo_map2fmri(R_ds, sprintf('%s/corr_%s_sub%d.nii', out_dir, tp_s{tp}, s))
        %end
    end
end
