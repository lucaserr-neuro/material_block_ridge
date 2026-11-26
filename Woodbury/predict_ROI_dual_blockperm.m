function [mean_score, run_correlations] = predict_ROI_dual_blockperm(dprecomp, fold_perm)
% fold_perm: n x B matrix; row ig = block permutation for fold ig
%            identity rows = true analysis

n = dprecomp.n;
data_target = dprecomp.data_target;
mu_y = dprecomp.mu_y;
B = size(fold_perm,2);
run_correlations = NaN(n,1);

    for ig = 1:n
        j   = ig;
        pi_ = fold_perm(ig,:);
    
        k_test = 0;
        for b = 1:B
            k_test = k_test + dprecomp.Kc{j}{pi_(b), b};
        end
    
        R = dprecomp.R{j};
        Y_train = data_target(dprecomp.idx_store{j},:);
        alpha = R \ (R' \ Y_train);
    
        prediction = k_test' * alpha + mu_y(ig,:);
        run_correlations(ig) = corr(data_target(ig,:)', prediction', 'Rows','complete');
        
        
    end
mean_score = mean(run_correlations,'omitnan');
end
