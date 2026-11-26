function dprecomp = precompute_sphere_ridge_dual_blocks(data_source, blocks, data_target, lambda)
% blocks: cell array, blocks{b} = column indices of block b
[n, ~] = size(data_source);
m_target = size(data_target,2);

Gxx_full = data_source * data_source';   % n x n Gram matrix -- the ONLY place
                                          % the full voxel data gets touched
RowSum   = sum(Gxx_full,2);              % n x 1
TotalSum = sum(Gxx_full(:));             % scalar

Sy_full = sum(data_target,1);
mu_y = zeros(n, m_target);
for ig = 1:n
    mu_y(ig,:) = (Sy_full - data_target(ig,:)) / (n-1); %computes mean of the runs used in training set
end

R = cell(n,1);          
idx_store = cell(n,1);  %  original rows are training when j is excluded
k_test_store = cell(n,1);

for j = 1:n

    %How similar is run j to all runs (including itself)?
    RowDot_j = (RowSum - Gxx_full(:,j)) / (n-1);          % n x 1, x_a . mu_x_j

    %How similar is the group average to itself?(???)
    c_j = (TotalSum - 2*RowSum(j) + Gxx_full(j,j)) / (n-1)^2;  % ||mu_x_j||^2

    % centered Gram matrix under mu_x_j (same trick as kernel-PCA centering)
    % Centering the values, by subtracting the group average
    Ktilde_j = Gxx_full - RowDot_j*ones(1,n) - ones(n,1)*RowDot_j' + c_j;

    idx = setdiff(1:n, j);
    K_train_j = Ktilde_j(idx, idx);     % (n-1) x (n-1)
    k_test_j  = Ktilde_j(idx, j);       % (n-1) x 1

    R{j} = chol(K_train_j + lambda*eye(n-1)); %more efficient factoring
    idx_store{j} = idx;
    k_test_store{j} = k_test_j;
end

dprecomp.n = n;
dprecomp.m_target = m_target;
dprecomp.data_target = data_target;
dprecomp.mu_y = mu_y;
dprecomp.R = R;
dprecomp.idx_store = idx_store;
dprecomp.k_test_store = k_test_store;
dprecomp.lambda = lambda;
n = dprecomp.n;
B = numel(blocks);

% block Gram matrices: the only extra contact with the voxel data
G = cell(B,B);
for a = 1:B
    for b = 1:B
        G{a,b} = data_source(:,blocks{a}) * data_source(:,blocks{b})';
    end
end

Kc = cell(n,1);
for j = 1:n
    idx = dprecomp.idx_store{j};
    Kc{j} = cell(B,B);
    for a = 1:B            % block sitting in the training rows
        Gaa = G{a,a}(idx,idx);
        t1  = mean(Gaa,2);                 % (n-1) x 1 : x_i^a . mu_a
        t3  = mean(Gaa(:));                % mu_a . mu_a
        for b = 1:B        % block sitting in the held-out row
            Gab = G{a,b};
            t2  = mean(Gab(idx,j));        % mu_a . x_j^b
            Kc{j}{a,b} = Gab(idx,j) - t1 - t2 + t3; % this is the deameaning
        end
    end
end
dprecomp.Kc = Kc;
end
