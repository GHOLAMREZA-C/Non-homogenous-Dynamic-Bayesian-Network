% HMM_DBN_YEAST_full_final.m
% Full HMM-DBN MCMC implementation with:
%  - two-dataset concatenation support
%  - thinning then burn-in in sample-space (as paper: 200*I with I=500 -> 100000 iters, thin=100 -> 1000 samples, burnin_samples=500)
%  - H independent chains, PSRF (Gelman-Rubin) for edges
%  - AUC-PR computed on pooled posterior mean (post-burnin), AUC on last-sample and MAP
%  - threshold evaluation at zeta=0.8
%  - boxplots of posterior edge distributions
% Author: ChatGPT-assisted (GPT-5 Thinking mini)
% Date: 2025-08-10 (final)
%
% USAGE:
%  - Put data_off_original.mat and data_on_original.mat (or one file) in same folder
%  - Edit parameters below if needed, then run:
%       >> HMM_DBN_YEAST_full_final
%
% NOTE:
%  - Requires Statistics Toolbox for gamrnd (if not available, replace with custom gamma draw).
%  - Long runs (num_iters=100000) are time-consuming. Test with smaller values first.

clearvars; close all; rng(12345);

%% -------------------- User settings (changeable) --------------------
use_two_datasets = true;
datafile1 = './data_off_original.mat';
datafile2 = './data_on_original.mat';

% Article-like schedule (set for final run)
num_iters = 100000;   % total iterations per chain
thin = 100;           % thinning interval -> total_samples = num_iters/thin
burnin_samples = 500; % burn-in in sample-space after thinning (paper discards first 500 of 1000)
H = 4;                % number of independent chains

% For quick testing (uncomment to overwrite)
% num_iters = 2000; thin = 10; burnin_samples = 50; H = 3;

% Model hyperparams
F = 3; KMAX = 10;
A_sigma = 0.005; B_sigma = 0.005;
A_delta = 2; B_delta = 0.2;

% HMM prior
alpha_trans = 1;
sticky_kappa = 5;

% mixing moves probs
p_mix_moves = 0.5;
p_each_mix = 1/3;

% Threshold for binary evaluation
zeta_thresh = 0.8;

% Output file
save_filename = 'HMM_DBN_YEAST_full_final_results.mat';

%% -------------------- Load data (support 1 or 2 datasets) --------------------
if use_two_datasets
    if ~isfile(datafile1), error('File not found: %s', datafile1); end
    if ~isfile(datafile2), error('File not found: %s', datafile2); end
    S1 = load(datafile1); S2 = load(datafile2);
    Y1 = extract_matrix_from_struct(S1);
    Y2 = extract_matrix_from_struct(S2);
    if size(Y1,1) ~= size(Y2,1)
        error('Mismatch in number of nodes (rows) between the two datasets.');
    end
    % Option: put a small gap (NaN) between series to avoid linking across boundary.
    % If you want continuous concatenation, set gapNaN = false.
    gapNaN = false;
    if gapNaN
        Y = [Y1, NaN(size(Y1,1),1), Y2];
    else
        Y = [Y1, Y2];
    end
    fprintf('Loaded and concatenated two datasets: sizes T1=%d, T2=%d -> T=%d\n', size(Y1,2), size(Y2,2), size(Y,2));
else
    if ~isfile(datafile1), error('File not found: %s', datafile1); end
    S1 = load(datafile1);
    Y = extract_matrix_from_struct(S1);
    fprintf('Loaded single dataset: T=%d\n', size(Y,2));
end
[N, T] = size(Y);

% Standardize genes
standardize = true;
if standardize
    muY = mean(Y,2); sdY = std(Y,0,2) + eps;
    for g=1:N, Y(g,:) = (Y(g,:) - muY(g))./sdY(g); end
end

%% --- True adjacency (user-provided) - user can edit if needed ---
true_adj = zeros(N);
if N==5
    true_adj(1,2)=1; true_adj(2,4)=1; true_adj(2,3)=1;
    true_adj(3,5)=1; true_adj(3,1)=1; true_adj(3,4)=1;
    true_adj(4,2)=1; true_adj(5,1)=1;
else
    warning('true_adj is zero because N~=5. Edit true_adj if you have ground truth.');
end

%% -------------------- Precompute --------------------
total_samples = floor(num_iters / thin);
if total_samples <= burnin_samples
    error('Total thinned samples (%d) must be > burnin_samples (%d). Adjust num_iters/thin/burnin.', total_samples, burnin_samples);
end
fprintf('Plan: num_iters=%d thin=%d -> total_samples=%d, burnin_samples=%d -> kept=%d per chain\n', ...
    num_iters, thin, total_samples, burnin_samples, total_samples - burnin_samples);

%% -------------------- Run H independent chains --------------------
adj_samples_chain = cell(H,1);
edge_post_chain = zeros(N,N,H);
chain_logpost = nan(H,1);

for h = 1:H
    rng(12345 + h);  % different seed per chain
    fprintf('\n--- Starting chain %d / %d ---\n', h, H);
    [adj_samples_h, accept_stats, final_M, final_V, final_sigma2, final_delta_inv, logpost_chain] = ...
        run_single_chain_full(Y, num_iters, thin, F, KMAX, A_sigma, B_sigma, A_delta, B_delta, ...
                              alpha_trans, sticky_kappa, p_mix_moves, p_each_mix);
    adj_samples_chain{h} = adj_samples_h;
    chain_logpost(h) = logpost_chain;
    % compute marginal posterior per chain (post-burnin)
    edge_post_chain(:,:,h) = mean(adj_samples_h(:,:, (burnin_samples+1):end), 3);
    fprintf('Chain %d done: mean posterior edge prob (post-burnin) = %.4f\n', h, mean(edge_post_chain(:,:,h), 'all'));
end

%% -------------------- Pool and compute performance --------------------
% pooled mean over all post-burnin samples from all chains
all_post_samples = [];
for h=1:H
    sidx = (burnin_samples+1):total_samples;
    all_post_samples = cat(3, all_post_samples, adj_samples_chain{h}(:,:,sidx));
end
edge_post_pooled = mean(all_post_samples, 3);

% compute PR/AUC on pooled posterior mean (this is what paper uses)
[PR_pooled, AUC_PR_pooled] = compute_PR_and_AUC(true_adj, edge_post_pooled);
fprintf('\nAUC-PR (pooled posterior mean) = %.4f\n', AUC_PR_pooled);

% compute threshold evaluation at zeta_thresh
E_zeta = edge_post_pooled > zeta_thresh;
TP = sum((E_zeta(:)==1) & (true_adj(:)==1));
FP = sum((E_zeta(:)==1) & (true_adj(:)==0));
FN = sum((E_zeta(:)==0) & (true_adj(:)==1));
prec_z = TP / max(1, (TP+FP));
rec_z  = TP / max(1, (TP+FN));
fprintf('Threshold zeta=%.2f: TP=%d FP=%d FN=%d Precision=%.4f Recall=%.4f\n', zeta_thresh, TP, FP, FN, prec_z, rec_z);

% compute AUC on last sample per chain and MAP sample
AUC_last_ch = nan(H,1);
last_adj_ch = zeros(N,N,H);
for h=1:H
    last_adj_ch(:,:,h) = adj_samples_chain{h}(:,:,end);
    [~, AUC_last_ch(h)] = compute_PR_and_AUC(true_adj, double(last_adj_ch(:,:,h)));
    fprintf('Chain %d: AUC-PR (last thinned sample) = %.4f\n', h, AUC_last_ch(h));
end
% MAP: pick sample (over all post-burnin pooled samples) with max log-posterior approximation.
% Simple heuristic: compute approximate logpost for each pooled sample and pick max.
num_pooled = size(all_post_samples,3);
best_logpost = -Inf; best_sample = [];
for s=1:num_pooled
    % reconstruct adjacency from pooled sample index s: all_post_samples(:,:,s)
    curr_adj = all_post_samples(:,:,s);
    % approximate logposterior by summing node marginal log-lik with current adjacency:
    % NOTE: expensive: we'll approximate by counting agreement with pooled posterior (fast heuristic).
    % For a true MAP one would need the stored parameter states; here pick sample closest to pooled mean:
    curr_diff = sum(abs(curr_adj(:) - edge_post_pooled(:)));
    score = -curr_diff;
    if score > best_logpost
        best_logpost = score;
        best_sample = curr_adj;
    end
end
[~, AUC_MAP] = compute_PR_and_AUC(true_adj, double(best_sample));
fprintf('AUC-PR (approx MAP by closeness to pooled mean) = %.4f\n', AUC_MAP);

%% -------------------- PSRF computation (Gelman-Rubin) --------------------
% For each chain compute per-edge marginal probability (post-burnin)
m = total_samples - burnin_samples; % per chain post-burnin samples
P_edges = zeros(N*N, H);
Var_edges = zeros(N*N, H);
for h=1:H
    samp = adj_samples_chain{h}(:,:, (burnin_samples+1):end); % N x N x m
    V = reshape(samp, N*N, m);
    P_edges(:,h) = mean(V, 2);
    Var_edges(:,h) = var(V, 0, 2);
end

% between-chain variance B and within-chain variance W
mean_over_chains = mean(P_edges, 2);
B = m / (H - 1) * sum( (P_edges - mean_over_chains).^2 , 2 );
W = mean(Var_edges, 2);

var_hat = ((m - 1)/m) * W + (1/m) * B;
PSRF = sqrt(var_hat ./ (W + eps));

frac_below_1p1 = mean(PSRF < 1.1);
frac_below_1p01 = mean(PSRF < 1.01);
fprintf('\nPSRF: fraction edges PSRF<1.1 = %.3f, PSRF<1.01 = %.3f\n', frac_below_1p1, frac_below_1p01);

%% -------------------- Plots and boxplots --------------------
figure; imagesc(edge_post_pooled); colorbar; title('Pooled marginal edge posterior (post-burnin)'); xlabel('target'); ylabel('source');

% PR curve (pooled)
figure; plot(PR_pooled.rec, PR_pooled.prec, '-','LineWidth',2);
xlabel('Recall'); ylabel('Precision'); title(sprintf('PR pooled (AUC=%.4f)', AUC_PR_pooled)); xlim([0 1]); ylim([0 1]);

% boxplots for edges (choose ordering by mean prob)
edges_idx = []; labels = {};
for i=1:N, for j=1:N, if i~=j, edges_idx(end+1,:) = [i,j]; labels{end+1} = sprintf('%d->%d', i, j); end; end; end
E = size(edges_idx,1);
edge_samples_matrix = zeros(E, num_pooled);
for s=1:num_pooled
    adjs = all_post_samples(:,:,s);
    for e=1:E
        edge_samples_matrix(e,s) = adjs(edges_idx(e,1), edges_idx(e,2));
    end
end
% order by posterior mean
mean_prob = mean(edge_samples_matrix,2);
[~, ord] = sort(mean_prob, 'descend');
topk = min(60, E);
sel = ord(1:topk);
figure('Position',[100 100 max(900,30*topk) 400]);
boxplot(edge_samples_matrix(sel,:)', 'Labels', labels(sel), 'LabelOrientation', 'inline');
xtickangle(45); title('Posterior boxplots for top edges');

%% -------------------- Save results --------------------
save(save_filename, 'edge_post_pooled', 'edge_post_chain', 'adj_samples_chain', 'last_adj_ch', ...
    'AUC_PR_pooled', 'AUC_last_ch', 'AUC_MAP', 'PSRF', 'frac_below_1p1', 'frac_below_1p01', 'true_adj');
fprintf('Saved results to %s\n', save_filename);

%% ========================= SUBFUNCTIONS =========================

function M = extract_matrix_from_struct(S)
    vars = fieldnames(S); M = [];
    for i=1:length(vars)
        v = S.(vars{i});
        if ismatrix(v) && ~isscalar(v)
            M = v; return;
        end
    end
    if isempty(M), error('No matrix variable found in .mat file'); end
end

function [adj_samples_h, accept_stats, final_M, final_V, final_sigma2, final_delta_inv, logpost_chain] = ...
    run_single_chain_full(Y, num_iters, thin, F, KMAX, A_sigma, B_sigma, A_delta, B_delta, ...
                          alpha_trans, sticky_kappa, p_mix_moves, p_each_mix)
    % Implementation of one chain. Returns N x N x total_samples logical array.
    [N, T] = size(Y);
    total_samples = floor(num_iters / thin);
    % initialize
    M_curr = cell(N,1); for g=1:N, M_curr{g} = []; end
    V_curr = cell(N,1); for g=1:N, V_curr{g} = ones(1,T); end
    K_curr = ones(N,1);
    W_curr = cell(N,1); for g=1:N, W_curr{g} = {}; end
    A_curr = cell(N,1); for g=1:N, A_curr{g} = 1; end
    sigma2_curr = ones(N,1) * var(Y(:)) * 2;
    delta_inv_curr = ones(N,1) * 0.25;
    adj_samples_h = false(N,N,total_samples);
    sample_idx = 0;
    accept_counts = struct('parents',zeros(N,1),'mix',zeros(N,1),'inc_exc',zeros(N,1),'birth',zeros(N,1));
    t_start = tic;
    for iter=1:num_iters
        % 1) sample local params per node
        for g=1:N
            parents = M_curr{g};
            [Yg, X_by_t] = build_node_design(Y,g,parents);
            Vg = V_curr{g}(2:end); K = max([1, max(Vg)]);
            p = size(X_by_t,1);
            Wk = cell(K,1);
            for k=1:K
                idx = find(Vg==k);
                if isempty(idx), Wk{k}=zeros(p,1); continue; end
                Xk = X_by_t(:,idx)'; yk = Yg(idx)';
                delta = 1 / delta_inv_curr(g);
                prior_prec = delta * eye(p);
                Sigma_inv = prior_prec + (1/sigma2_curr(g)) * (Xk' * Xk);
                [R,flag] = chol(Sigma_inv);
                if flag~=0, Sigma_inv = Sigma_inv + 1e-8*eye(size(Sigma_inv)); R = chol(Sigma_inv); end
                Sigma = (R'\(R\eye(p)));
                mu_w = (1/sigma2_curr(g)) * (Sigma * (Xk' * yk));
                Wk{k} = mu_w + (R \ randn(p,1));
            end
            % sigma2
            RSS=0; Nobs=0;
            for k=1:K
                idx=find(Vg==k);
                if isempty(idx), continue; end
                Xk = X_by_t(:,idx)'; yk = Yg(idx)'; wk = Wk{k};
                resid = yk - Xk * wk; RSS = RSS + sum(resid.^2); Nobs = Nobs + length(idx);
            end
            shape_post = A_sigma + Nobs/2;
            scale_post = B_sigma + 0.5 * RSS;
            tau = gamrnd(shape_post, 1/scale_post);
            sigma2_curr(g) = 1 / tau;
            % delta_inv
            total_dim=0; sum_w2=0;
            for k=1:K, wk=Wk{k}; total_dim=total_dim+numel(wk); sum_w2 = sum_w2 + wk'*wk; end
            shape_d = A_delta + 0.5 * total_dim;
            rate_d = B_delta + 0.5 * sum_w2;
            delta_inv_curr(g) = gamrnd(shape_d, 1/rate_d);
            W_curr{g} = Wk;
            % adapt A_curr size
            if isscalar(A_curr{g}) && A_curr{g}==1
                A_curr{g} = ones(max(1,K), max(1,K))/max(1,K);
            else
                oldA = A_curr{g}; oldK = size(oldA,1);
                if K ~= oldK
                    newA = ones(K,K)*(1/K);
                    m = min(K,oldK); newA(1:m,1:m) = oldA(1:m,1:m);
                    A_curr{g} = bsxfun(@rdivide, newA, sum(newA,2)+eps);
                end
            end
        end

        % 2) MH for parents
        for g=1:N
            [M_prop, acc] = propose_parents_and_accept(g, Y, M_curr{g}, V_curr{g}, sigma2_curr(g), delta_inv_curr(g), F);
            if acc, M_curr{g} = M_prop; accept_counts.parents(g)=accept_counts.parents(g)+1; end
        end

        % 3) FFBS allocations
        for g=1:N
            parents = M_curr{g};
            Wk = W_curr{g};
            if isempty(Wk), Wk = {zeros(size(build_node_design(Y,g,parents),1),1)}; end
            [Vnew, Anew] = sample_hmm_ffbs(Y, g, parents, V_curr{g}, Wk, sigma2_curr(g), A_curr{g}, alpha_trans, sticky_kappa);
            [~,~,Vnew(2:end)] = unique(Vnew(2:end),'stable');
            V_curr{g} = Vnew; A_curr{g} = Anew;
        end

        % 4) Extra allocation moves
        for g=1:N
            if rand < p_mix_moves
                r = rand;
                if r < p_each_mix
                    [V_curr{g}, acc] = M1_move_full(Y, g, M_curr{g}, V_curr{g}, sigma2_curr(g), delta_inv_curr(g));
                elseif r < 2*p_each_mix
                    [V_curr{g}, acc] = M2_move_full(Y, g, M_curr{g}, V_curr{g}, sigma2_curr(g), delta_inv_curr(g));
                else
                    [V_curr{g}, ~, acc] = EA_move_full(Y, g, M_curr{g}, V_curr{g}, K_curr(g), sigma2_curr(g), delta_inv_curr(g), KMAX);
                end
                if acc, accept_counts.mix(g)=accept_counts.mix(g)+1; end
            else
                if rand < 0.5
                    [V_curr{g}, acc] = inclusion_exclusion_move_full(Y, g, M_curr{g}, V_curr{g}, sigma2_curr(g), delta_inv_curr(g));
                    if acc, accept_counts.inc_exc(g)=accept_counts.inc_exc(g)+1; end
                else
                    [V_curr{g}, K_new, acc_b, acc_d] = birth_death_move_full(Y, g, M_curr{g}, V_curr{g}, K_curr(g), sigma2_curr(g), delta_inv_curr(g), KMAX);
                    K_curr(g) = K_new;
                    if acc_b, accept_counts.birth(g)=accept_counts.birth(g)+1; end
                    if acc_d, accept_counts.death(g)=accept_counts.death(g)+1; end
                end
            end
            [~,~,V_curr{g}(2:end)] = unique(V_curr{g}(2:end),'stable');
        end

        % save thinned sample
        if mod(iter, thin) == 0
            sample_idx = sample_idx + 1;
            curr_adj = zeros(N,N);
            for g=1:N, for p = M_curr{g}, curr_adj(p,g) = 1; end; end
            adj_samples_h(:,:,sample_idx) = logical(curr_adj);
        end
    end % end iter

    % approximate logpost of final structure
    final_M = M_curr; final_V = V_curr; final_sigma2 = sigma2_curr; final_delta_inv = delta_inv_curr;
    logpost_chain = 0;
    for g=1:N
        logpost_chain = logpost_chain + log_marginal_likelihood_node(Y, g, M_curr{g}, V_curr{g}, sigma2_curr(g), delta_inv_curr(g));
    end
    accept_stats = accept_counts;
end

% ---------- now include previously defined helper functions below ----------
%% -------------------- Core helper functions (reused) --------------------
% For brevity, all helper functions used above are defined below: build_node_design,
% log_marginal_likelihood_node, propose_parents_and_accept, M1_move_full, M2_move_full,
% EA_move_full, inclusion_exclusion_move_full, birth_death_move_full, find_runs,
% sample_hmm_ffbs, logsumexp, sample_discrete, dirichlet_sample, compute_PR_and_AUC.

% ---------- build_node_design ----------
function [Yg, X_by_t] = build_node_design(Y, g, parents)
    [Nall, Tall] = size(Y);
    if isempty(parents)
        X_by_t = ones(1, Tall-1);
    else
        X_by_t = [ones(1, Tall-1); Y(parents,1:end-1)];
    end
    Yg = Y(g,2:end);
end

% ---------- log_marginal_likelihood_node ----------
function logp = log_marginal_likelihood_node(Y, g, parents, Vg_full, sigma2, delta_inv)
    [Yg, X_by_t] = build_node_design(Y, g, parents);
    Vg = Vg_full(2:end);
    K = max(Vg);
    delta = 1 / delta_inv;
    logp = 0;
    for k=1:K
        idx = find(Vg==k);
        nk = length(idx);
        if nk==0, continue; end
        Xk = X_by_t(:, idx)'; yk = Yg(idx)';
        p = size(Xk,2);
        prior_prec = delta * eye(p);
        post_prec = prior_prec + (1/sigma2) * (Xk' * Xk);
        [Rpost, flag] = chol(post_prec);
        if flag~=0
            post_prec = post_prec + 1e-8*eye(size(post_prec));
            Rpost = chol(post_prec);
        end
        logdet_post = 2 * sum(log(diag(Rpost)));
        [Rprior, flag2] = chol(prior_prec);
        if flag2~=0
            prior_prec = prior_prec + 1e-8*eye(size(prior_prec));
            Rprior = chol(prior_prec);
        end
        logdet_prior = 2 * sum(log(diag(Rprior)));
        rhs = (1/sigma2) * (Xk' * yk);
        mu_post = Rpost \ (Rpost' \ rhs);
        quad = (yk' * yk) / sigma2 - (rhs' * mu_post);
        term = -0.5 * ( nk*log(2*pi*sigma2) + logdet_prior - logdet_post + quad );
        logp = logp + term;
    end
end

% ---------- propose_parents_and_accept ----------
function [M_new, accept] = propose_parents_and_accept(g, Y, M_old, Vg_full, sigma2, delta_inv, F)
    Nall = size(Y,1);
    cand_sets = {};
    if ~isempty(M_old)
        for i=1:length(M_old)
            cand_sets{end+1} = setdiff(M_old, M_old(i));
        end
    end
    if length(M_old) < F
        for p=1:Nall
            if p~=g && ~ismember(p, M_old)
                cand_sets{end+1} = sort([M_old p]);
            end
        end
    end
    if ~isempty(M_old)
        for i=1:length(M_old)
            for q=1:Nall
                if q~=g && ~ismember(q, M_old)
                    tmp = M_old; tmp(tmp==M_old(i)) = q;
                    cand_sets{end+1} = sort(tmp);
                end
            end
        end
    end
    if isempty(cand_sets)
        M_new = M_old; accept = false; return;
    end
    idx = randi(length(cand_sets));
    M_prop = cand_sets{idx};
    logp_old = log_marginal_likelihood_node(Y, g, M_old, Vg_full, sigma2, delta_inv);
    logp_prop = log_marginal_likelihood_node(Y, g, M_prop, Vg_full, sigma2, delta_inv);
    % optional prior penalty on parent set size can be added here
    log_acc = logp_prop - logp_old;
    if log(rand) < log_acc
        M_new = M_prop; accept = true;
    else
        M_new = M_old; accept = false;
    end
end

% ---------- M1, M2, EA moves (as before) ----------
function [V, accepted] = M1_move_full(Y, g, parents, Vg_full, sigma2, delta_inv)
    V = Vg_full;
    t = randi([2, size(Y,2)]);
    old = V(t);
    K = max(V(2:end));
    choices = [1:K K+1];
    choices(choices==old) = [];
    prop = choices(randi(length(choices)));
    Vprop = V; Vprop(t) = prop;
    logp_old = log_marginal_likelihood_node(Y, g, parents, V, sigma2, delta_inv);
    logp_prop = log_marginal_likelihood_node(Y, g, parents, Vprop, sigma2, delta_inv);
    if log(rand) < (logp_prop - logp_old)
        V = Vprop; accepted = true;
        [~, ~, newlabs] = unique(V(2:end),'stable'); V(2:end) = newlabs;
    else
        accepted = false;
    end
end

function [V, accepted] = M2_move_full(Y, g, parents, Vg_full, sigma2, delta_inv)
    V = Vg_full;
    T = size(Y,2);
    t1 = randi([2,T]); t2 = randi([2,T]);
    if t1>t2, tmp=t1; t1=t2; t2=tmp; end
    oldlabels = unique(V(2:end))'; % row
    K = length(oldlabels);
    choices = [oldlabels, max(oldlabels)+1];
    prop_label = choices(randi(length(choices)));
    Vprop = V;
    Vprop(t1:t2) = prop_label;
    logp_old = log_marginal_likelihood_node(Y, g, parents, V, sigma2, delta_inv);
    logp_prop = log_marginal_likelihood_node(Y, g, parents, Vprop, sigma2, delta_inv);
    if log(rand) < (logp_prop - logp_old)
        V = Vprop; accepted = true;
        [~, ~, newlabs] = unique(V(2:end),'stable'); V(2:end) = newlabs;
    else
        accepted = false;
    end
end

function [V, Knew, accepted] = EA_move_full(Y, g, parents, Vg_full, Kcurr, sigma2, delta_inv, KMAX)
    V = Vg_full; accepted = false; Knew = Kcurr;
    if rand < 0.5 && Kcurr < KMAX
        Vsub = V(2:end); labels = unique(Vsub);
        cand = labels(randi(length(labels)));
        idx = find(Vsub==cand);
        if length(idx) < 2, return; end
        mask = rand(size(idx)) > 0.5;
        if all(mask) || ~any(mask), mask(1) = ~mask(1); end
        idx_new = idx(mask);
        Vprop = V; newlabel = max(Vprop(2:end))+1;
        Vprop(1+idx_new) = newlabel;
        logp_old = log_marginal_likelihood_node(Y,g,parents,V,sigma2,delta_inv);
        logp_prop = log_marginal_likelihood_node(Y,g,parents,Vprop,sigma2,delta_inv);
        if log(rand) < (logp_prop - logp_old)
            V = Vprop; Knew = Kcurr+1; accepted = true;
            [~, ~, newlabs] = unique(V(2:end),'stable'); V(2:end) = newlabs;
        end
    else
        Vsub = V(2:end); labels = unique(Vsub);
        if length(labels) < 2, return; end
        perm = labels(randperm(length(labels)));
        l1 = perm(1); l2 = perm(2);
        Vprop = V; Vprop(Vprop==l2) = l1;
        [~, ~, newlabs] = unique(Vprop(2:end),'stable'); Vprop(2:end) = newlabs;
        logp_old = log_marginal_likelihood_node(Y,g,parents,V,sigma2,delta_inv);
        logp_prop = log_marginal_likelihood_node(Y,g,parents,Vprop,sigma2,delta_inv);
        if log(rand) < (logp_prop - logp_old)
            V = Vprop; Knew = max(1,Kcurr-1); accepted = true;
        end
    end
end

function [Vnew, accepted] = inclusion_exclusion_move_full(Y, g, parents, Vg_full, sigma2, delta_inv)
    V = Vg_full; accepted = false;
    T = size(Y,2);
    t = randi([3, T-1]);
    if V(t-1) == V(t+1) && V(t) ~= V(t-1)
        Vprop = V; Vprop(t) = V(t-1);
        logp_old = log_marginal_likelihood_node(Y,g,parents,V,sigma2,delta_inv);
        logp_prop = log_marginal_likelihood_node(Y,g,parents,Vprop,sigma2,delta_inv);
        if log(rand) < (logp_prop - logp_old)
            Vnew = Vprop; accepted = true; return;
        end
    end
    runs = find_runs(V(2:end)); longruns = runs([runs.len] >= 2);
    if isempty(longruns), Vnew = V; return; end
    r = longruns(randi(length(longruns)));
    t1 = r.start+1; t2 = r.start + r.len; mid = floor((t1+t2)/2);
    Vprop = V; newlabel = max(V(2:end))+1; Vprop(mid) = newlabel;
    logp_old = log_marginal_likelihood_node(Y,g,parents,V,sigma2,delta_inv);
    logp_prop = log_marginal_likelihood_node(Y,g,parents,Vprop,sigma2,delta_inv);
    if log(rand) < (logp_prop - logp_old)
        Vnew = Vprop; accepted = true;
    else Vnew = V; end
end

function [Vnew, Knew, acc_b, acc_d] = birth_death_move_full(Y, g, parents, Vg_full, Kcurr, sigma2, delta_inv, KMAX)
    V = Vg_full; acc_b=false; acc_d=false; Knew=Kcurr;
    if rand < 0.5 && Kcurr < KMAX
        Vsub = V(2:end); labels = unique(Vsub);
        cand = labels(randi(length(labels))); idx = find(Vsub==cand);
        if length(idx) < 2, Vnew = V; return; end
        splitpos = idx(randi(length(idx)-1)); tosplit = idx(idx>splitpos);
        if isempty(tosplit), Vnew = V; return; end
        Vprop = V; newlabel = max(V(2:end))+1; Vprop(1+tosplit) = newlabel;
        logp_old = log_marginal_likelihood_node(Y,g,parents,V,sigma2,delta_inv);
        logp_prop = log_marginal_likelihood_node(Y,g,parents,Vprop,sigma2,delta_inv);
        if log(rand) < (logp_prop - logp_old)
            Vnew = Vprop; Knew = Kcurr+1; acc_b=true; [~,~,Vnew(2:end)] = unique(Vnew(2:end),'stable'); return;
        else Vnew = V; return; end
    else
        Vsub = V(2:end); labels = unique(Vsub); if length(labels)<2, Vnew = V; return; end
        seq = Vsub; adj_pairs = [];
        for t=2:length(seq), if seq(t)~=seq(t-1), adj_pairs=[adj_pairs; seq(t-1), seq(t)]; end; end
        if isempty(adj_pairs), Vnew = V; return; end
        pick = adj_pairs(randi(size(adj_pairs,1)), :); Vprop = V; Vprop(Vprop==pick(2)) = pick(1);
        [~,~,Vprop(2:end)] = unique(Vprop(2:end),'stable');
        logp_old = log_marginal_likelihood_node(Y,g,parents,V,sigma2,delta_inv);
        logp_prop = log_marginal_likelihood_node(Y,g,parents,Vprop,sigma2,delta_inv);
        if log(rand) < (logp_prop - logp_old), Vnew = Vprop; Knew = max(1,Kcurr-1); acc_d=true; return; else Vnew = V; return; end
    end
end

function runs = find_runs(vec)
    n = length(vec); runs = struct('val',{},'start',{},'len',{});
    if n==0, return; end
    cur = vec(1); st=1; len=1; idx=1;
    for i=2:n
        if vec(i)==cur, len=len+1; else runs(idx).val=cur; runs(idx).start=st; runs(idx).len=len; idx=idx+1; cur=vec(i); st=i; len=1; end
    end
    runs(idx).val = cur; runs(idx).start = st; runs(idx).len = len;
end

% ---------- sample_hmm_ffbs (fixed) ----------
function [Vnew, Anew] = sample_hmm_ffbs(Y, g, parents, Vcurr_full, Wk, sigma2, Aprev, alpha_trans, sticky_kappa)
    sigma2 = sigma2(1);
    [Yg, X_by_t] = build_node_design(Y,g,parents);
    Tlen = size(Y,2); S = Tlen - 1;
    Vnew = Vcurr_full;
    K = max([1, max(Vcurr_full(2:end))]);
    p = size(X_by_t,1);
    if length(Wk) < K, for kk=(length(Wk)+1):K, Wk{kk}=zeros(p,1); end; end
    for k=1:K
        if isempty(Wk{k}), Wk{k}=zeros(p,1); elseif size(Wk{k},1)~=p, Wtmp=Wk{k}; ncopy=min(length(Wtmp),p); tmp=zeros(p,1); tmp(1:ncopy)=Wtmp(1:ncopy); Wk{k}=tmp; end
    end
    log_emis = -Inf(S,K);
    for s=1:S
        xt = X_by_t(:,s)'; y = Yg(s);
        for k=1:K
            wk = Wk{k}; mu = xt * wk; resid = y - mu; ssr = sum((resid(:)).^2);
            log_emis(s,k) = -0.5*( numel(resid(:))*log(2*pi*sigma2) + ssr / sigma2 );
        end
    end
    if isempty(Aprev) || any(size(Aprev)~=[K K]), A = ones(K,K)/K;
    else oldA=Aprev; oldK=size(oldA,1); A=ones(K,K)/K; m=min(K,oldK); A(1:m,1:m)=oldA(1:m,1:m); A=bsxfun(@rdivide,A,sum(A,2)+eps); end
    logA = log(A + eps); pi0 = ones(1,K)/K; logpi0 = log(pi0 + eps);
    log_alpha = -Inf(S,K);
    log_alpha(1,:) = logpi0 + log_emis(1,:);
    for s=2:S
        tmp = bsxfun(@plus, log_alpha(s-1,:)', logA); % K x K
        log_alpha(s,:) = log_emis(s,:) + logsumexp(tmp,1);
    end
    z = zeros(S,1);
    v = log_alpha(S,:); v=v-max(v); prob = exp(v); prob = prob/sum(prob);
    z(S) = sample_discrete(prob);
    for s=S-1:-1:1
        j = z(s+1); logp = log_alpha(s,:)' + logA(:,j); logp = logp - max(logp); p = exp(logp); p = p / sum(p);
        z(s) = sample_discrete(p');
    end
    Vnew(2:end) = z';
    [~,~,Vnew] = unique(Vnew,'stable'); Knew = max(Vnew);
    counts = zeros(Knew,Knew);
    for t=1:(Tlen-1)
        i = Vnew(t); j = Vnew(t+1); counts(i,j) = counts(i,j) + 1;
    end
    Anew = zeros(Knew,Knew);
    for i=1:Knew
        alpha_vec = alpha_trans * ones(1,Knew) + counts(i,:);
        alpha_vec(i) = alpha_vec(i) + sticky_kappa;
        Anew(i,:) = dirichlet_sample(alpha_vec);
    end
end

% ---------- utilities ----------
function s = logsumexp(a, dim)
    if nargin==1, dim=1; end
    maxa = max(a,[],dim);
    maxa_expanded = repmat(maxa, size(a)./size(maxa));
    s = maxa + log(sum(exp(a - maxa_expanded), dim));
end

function idx = sample_discrete(p)
    p = p / (sum(p) + eps);
    c = cumsum(p); r = rand; idx = find(r <= c, 1, 'first');
    if isempty(idx), idx = length(p); end
end

function v = dirichlet_sample(alpha_vec)
    v = gamrnd(alpha_vec, 1);
    v = v / (sum(v) + eps);
end

function [PR, AUC] = compute_PR_and_AUC(trueM, scoreM)
    % scoreM: matrix of posterior probs or binary predictions
    true_vec = trueM(:);
    score_vec = scoreM(:);
    [svals, order] = sort(score_vec, 'descend');
    t_sorted = true_vec(order);
    tp = cumsum(t_sorted==1);
    fp = cumsum(t_sorted==0);
    prec = tp ./ (tp + fp + eps);
    rec = tp / max(1, sum(true_vec==1));
    % keep unique recall points, do trapezoid integration
    AUC = 0;
    for i=2:length(rec)
        AUC = AUC + (rec(i) - rec(i-1)) * prec(i);
    end
    PR.prec = prec; PR.rec = rec; PR.svals = svals;
end

