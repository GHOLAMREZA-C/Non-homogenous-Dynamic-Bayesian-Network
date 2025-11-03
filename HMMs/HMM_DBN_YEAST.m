% HMM_DBN_YEAST.m
% HMM-DBN with MCMC, on/off yeast data prep, standard trace plots, and full accuracy eval
% Author: (you)
% Date: 2025-08-16

clearvars; close all; clc; rng(12345);

%% -------------------- User settings --------------------
% اگر on/off داری این دوتا فایل رو ست کن:
data_on_file  = './data_on_original.mat';
data_off_file = './data_off_original.mat';

% اگر فقط یک ماتریس (مثلاً off) داری، از این استفاده می‌شود:
single_data_file = './data_off_original.mat';

% MCMC settings
num_iters   = 10000;    % برای کار واقعی بیشترش کن
thin        = 50;      % فاصله‌ی نگه‌داشتن نمونه‌ها
burnin      = 1000;    % burn-in روی iteration

% Model hyperparameters
F         = 3;         % حداکثر والد
KMAX      = 10;        % حداکثر حالات HMM
A_sigma   = 0.05;  B_sigma = 0.005;   % برای sigma^2
A_delta   = 2;     B_delta = 0.2;     % برای وزن‌ها

% Sticky HMM prior
alpha_trans  = 1;
sticky_kappa = 5;

% mixing moves
p_mix_moves = 0.5;
p_each_mix  = 1/3;

% AUC monitoring
auc_check_interval = 1000;
save_filename      = 'HMM_DBN_YEAST_results_trace_onoff.mat';

% Trace چند یال منتخب (برای N=5 پر می‌کنیم)
edges_to_trace = [];

%% -------------------- Load & PREPARE on/off YEAST data --------------------
Y = []; used_prep = false;
if isfile(data_on_file) && isfile(data_off_file)
    So = load(data_on_file);
    Sf = load(data_off_file);
    data_on_original  = pick_matrix_from_struct(So);
    data_off_original = pick_matrix_from_struct(Sf);
    if isempty(data_on_original) || isempty(data_off_original)
        error('Could not locate matrix in on/off files.');
    end
    % آماده‌سازی طبق کد پیشنهادی شما
    [data_on, data_off] = PREPARE_THE_YEAST_DATA(data_on_original, data_off_original);
    Y = [data_on, data_off];   % N x T
    used_prep = true;
    fprintf('Loaded on/off data and applied PREPARE_THE_YEAST_DATA.\n');
elseif isfile(single_data_file)
    S = load(single_data_file);
    Y = pick_matrix_from_struct(S);
    if isempty(Y), error('Could not find matrix variable in %s', single_data_file); end
    fprintf('Loaded single data matrix from %s.\n', single_data_file);
else
    error('No valid data files found.');
end
[N,T] = size(Y);
fprintf('Prepared data: N=%d, T=%d\n', N, T);

% True adjacency (as requested)
true_adj = zeros(N);
if N==5
    true_adj(1,2)=1; true_adj(2,4)=1; true_adj(2,3)=1;
    true_adj(3,5)=1; true_adj(3,1)=1; true_adj(3,4)=1;
    true_adj(4,2)=1; true_adj(5,1)=1;
else
    warning('true_adj not provided for N~=5. true_adj is zeros.');
end

% Default edges_to_trace
if isempty(edges_to_trace) && N==5
    edges_to_trace = [1 2; 2 3; 3 1; 3 4; 2 4];
end
Etrace = size(edges_to_trace,1);

%% -------------------- Optional extra standardization --------------------
% اگر داده‌ها با تابع on/off آماده شده‌اند، آن تابع z-score سراسری دارد؛ دوباره استاندارد نکن.
if ~used_prep
    muY = mean(Y,2); sdY = std(Y,0,2) + eps;
    Y = (Y - muY) ./ sdY;
    fprintf('Applied per-gene z-score (no on/off prep was used).\n');
end

%% -------------------- Initialize model state --------------------
M_curr = cell(N,1); for g=1:N, M_curr{g} = []; end
V_curr = cell(N,1); K_curr = zeros(N,1);
for g=1:N
    li = randi(3,1,T); li(1) = 1;
    [~,~,li2] = unique(li,'stable');
    V_curr{g} = li2; K_curr(g) = max(li2);
end
W_curr = cell(N,1); for g=1:N, W_curr{g} = {}; end
A_curr = cell(N,1); for g=1:N, A_curr{g} = 1; end
sigma2_curr    = ones(N,1) * var(Y(:)) * 2.0;
delta_inv_curr = ones(N,1) * 0.25;

edge_counts  = zeros(N,N);
samples_kept = 0;
max_kept_est = ceil(max(1,(num_iters - burnin)/max(1,thin)));
adj_samples  = false(N,N,max_kept_est);

accept_counts.parents = zeros(N,1);
accept_counts.birth   = zeros(N,1);
accept_counts.death   = zeros(N,1);
accept_counts.inc_exc = zeros(N,1);
accept_counts.mix     = zeros(N,1);

trace_K    = zeros(num_iters, N);
trace_AUC  = nan(ceil(num_iters/auc_check_interval),1); auc_idx = 0;
trace_edge = nan(num_iters, Etrace);

%% -------------------- MCMC --------------------
fprintf('Starting MCMC: %d iter, burnin %d, thin %d\n', num_iters, burnin, thin);
tstart = tic;
for iter = 1:num_iters
    % 1) Local params per node
    for g=1:N
        parents = M_curr{g};
        [Yg, X_by_t] = build_node_design(Y, g, parents); % Yg 1x(T-1), X p x (T-1)
        Vg = V_curr{g}(2:end);
        K  = max([1, max(Vg)]);
        p  = size(X_by_t,1);

        % sample w_k
        Wk = cell(K,1);
        for k=1:K
            idx = find(Vg==k);
            if isempty(idx), Wk{k} = zeros(p,1); continue; end
            Xk = X_by_t(:,idx)'; yk = Yg(idx)';
            delta = 1 / delta_inv_curr(g);
            prior_prec = delta * eye(p);
            Sigma_inv = prior_prec + (1/sigma2_curr(g)) * (Xk' * Xk);
            [R,flag] = chol(Sigma_inv);
            if flag~=0, Sigma_inv = Sigma_inv + 1e-8*eye(size(Sigma_inv)); R = chol(Sigma_inv); end
            Sigma = (R'\(R\eye(p)));
            mu_w  = (1/sigma2_curr(g)) * (Sigma * (Xk' * yk));
            Wk{k} = mu_w + (R \ randn(p,1));
        end

        % sample sigma2
        RSS=0; Nobs=0;
        for k=1:K
            idx = find(Vg==k);
            if isempty(idx), continue; end
            Xk = X_by_t(:,idx)'; yk = Yg(idx)'; wk = Wk{k};
            resid = yk - Xk * wk; RSS = RSS + sum(resid.^2); Nobs = Nobs + length(idx);
        end
        shape_post = A_sigma + Nobs/2;
        scale_post = B_sigma + 0.5 * RSS;
        tau = gamrnd(shape_post, 1/max(scale_post,eps));
        sigma2_curr(g) = 1 / max(tau, eps);

        % sample delta_inv
        total_dim = 0; sum_w2 = 0;
        for k=1:K
            wk = Wk{k}; total_dim = total_dim + numel(wk); sum_w2 = sum_w2 + wk'*wk;
        end
        shape_d = A_delta + 0.5 * total_dim;
        rate_d  = B_delta + 0.5 * sum_w2;
        delta_inv_curr(g) = gamrnd(shape_d, 1/max(rate_d,eps));

        W_curr{g} = Wk;

        if isscalar(A_curr{g}) && A_curr{g}==1
            A_curr{g} = ones(max(1,K), max(1,K)) / max(1,K);
        else
            oldA = A_curr{g}; oldK = size(oldA,1);
            if K ~= oldK
                newA = ones(K,K) * (1/K);
                m = min(K,oldK); newA(1:m,1:m) = oldA(1:m,1:m);
                newA = newA ./ max(sum(newA,2),eps);
                A_curr{g} = newA;
            end
        end
    end

    % 2) Parents MH
    for g=1:N
        [M_prop, accept] = propose_parents_and_accept(g, Y, M_curr{g}, V_curr{g}, sigma2_curr(g), delta_inv_curr(g), F);
        if accept, M_curr{g} = M_prop; accept_counts.parents(g)=accept_counts.parents(g)+1; end
    end

    % 3) FFBS + transitions
    for g=1:N
        parents = M_curr{g}; Wk = W_curr{g};
        if isempty(Wk), p = size(build_node_design(Y,g,parents),1); Wk = {zeros(p,1)}; end
        [Vnew, Anew] = sample_hmm_ffbs(Y, g, parents, V_curr{g}, Wk, sigma2_curr(g), A_curr{g}, alpha_trans, sticky_kappa);
        [~,~,Vnew] = unique(Vnew,'stable');
        V_curr{g} = Vnew; A_curr{g} = Anew; K_curr(g) = max(Vnew);
    end

    % 4) Mixing moves
    for g=1:N
        if rand < p_mix_moves
            r = rand;
            if r < p_each_mix
                [V_curr{g}, acc] = M1_move_full(Y, g, M_curr{g}, V_curr{g}, sigma2_curr(g), delta_inv_curr(g));
            elseif r < 2*p_each_mix
                [V_curr{g}, acc] = M2_move_full(Y, g, M_curr{g}, V_curr{g}, sigma2_curr(g), delta_inv_curr(g));
            else
                [V_curr{g}, K_curr(g), acc] = EA_move_full(Y, g, M_curr{g}, V_curr{g}, K_curr(g), sigma2_curr(g), delta_inv_curr(g), KMAX);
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
        [~,~,V_curr{g}] = unique(V_curr{g},'stable');
    end

    % traces
    trace_K(iter,:) = K_curr(:)';
    if Etrace>0
        for e=1:Etrace
            i = edges_to_trace(e,1); j = edges_to_trace(e,2);
            trace_edge(iter,e) = ismember(i, M_curr{j});
        end
    end

    % store adjacency sample
    if iter > burnin && mod(iter - burnin, thin) == 0
        samples_kept = samples_kept + 1;
        curr_adj = false(N,N);
        for g=1:N, for p = M_curr{g}, curr_adj(p,g) = true; end, end
        if samples_kept <= size(adj_samples,3)
            adj_samples(:,:,samples_kept) = curr_adj;
        else
            adj_samples(:,:,end+1) = curr_adj; %#ok<AGROW>
        end
        edge_counts = edge_counts + double(curr_adj);
    end

    % periodic AUC monitoring
    if mod(iter, auc_check_interval) == 0
        if samples_kept > 0
            tmp_edge_post = double(sum(adj_samples(:,:,1:samples_kept),3)/samples_kept);
            [AUCtmp, ~] = compute_AUC_PR_from_matrix(true_adj, tmp_edge_post);
        else
            AUCtmp = NaN;
        end
        auc_idx = auc_idx + 1; trace_AUC(auc_idx) = AUCtmp;
        fprintf('iter %d: kept %d samples, AUC-PR = %.4f\n', iter, samples_kept, AUCtmp);
    end

    if mod(iter, 500)==0
        fprintf('iter %d/%d (kept %d)\n', iter, num_iters, samples_kept);
    end
end
telapsed = toc(tstart);
fprintf('MCMC finished in %.1f sec. Samples kept: %d\n', telapsed, samples_kept);

%% -------------------- Posterior summaries & trace plots --------------------
if samples_kept > 0
    edge_post = double(sum(adj_samples(:,:,1:samples_kept),3)/samples_kept);
else
    edge_post = edge_counts / max(1,samples_kept);
end

% Trace: K per node
figure('Name','Trace K per node'); tiledlayout('flow');
for g=1:N
    nexttile; plot(1:num_iters, trace_K(:,g), '-');
    xlim([1 num_iters]); xlabel('iteration'); ylabel(sprintf('K_{%d}',g));
    title(sprintf('Node %d',g));
end

% Trace: selected edges
if Etrace>0
    figure('Name','Trace of selected edges'); tiledlayout('flow');
    for e=1:Etrace
        i = edges_to_trace(e,1); j = edges_to_trace(e,2);
        nexttile; stairs(1:num_iters, trace_edge(:,e), '-');
        ylim([-0.1 1.1]); xlim([1 num_iters]);
        xlabel('iteration'); ylabel('presence'); title(sprintf('Edge %d->%d', i, j));
    end
end

% Heatmap posterior P(edge)
figure('Name','Posterior edge probability');
imagesc(edge_post); colorbar; caxis([0 1]);
xlabel('target j'); ylabel('source i'); title('P(edge i->j)');

% Co-allocation
Vlen = T-1; coalloc = zeros(Vlen,Vlen);
for g=1:N
    Vg = V_curr{g}(2:end);
    for t1=1:Vlen, for t2=1:Vlen
        coalloc(t1,t2) = coalloc(t1,t2) + (Vg(t1)==Vg(t2));
    end, end
end
coalloc = coalloc / N;
figure('Name','Co-allocation'); imagesc(coalloc); colorbar;
title('Co-allocation (t \ge 2)');

%% -------------------- Reconstruction accuracy (network) --------------------
if any(true_adj(:))
    scores = edge_post; labelsM = true_adj;

    % AUC-PR & AUROC (بدون قطر)
    [AUC_PR_final, PRf] = compute_AUC_PR_from_matrix(labelsM, scores);
    [AUROC_final,  ROCf] = compute_AUC_ROC_from_matrix(labelsM, scores);

    % F1/SHD vs threshold
    mask = true(N); mask(1:N+1:end) = false;
    y = labelsM(mask); s = scores(mask);
    thrs = linspace(0,1,201);
    F1=zeros(size(thrs)); Prec=F1; Rec=F1; SHD=F1;
    Ppos = sum(y==1); E_true = Ppos;
    for ii=1:numel(thrs)
        thr = thrs(ii);
        yhat = s >= thr;
        TP = sum(yhat & (y==1)); FP = sum(yhat & (y==0)); FN = sum(~yhat & (y==1));
        Prec(ii) = TP / max(1, TP+FP);
        Rec(ii)  = TP / max(1, Ppos);
        F1(ii)   = 2*Prec(ii)*Rec(ii) / max(1e-12, Prec(ii)+Rec(ii));
        SHD(ii)  = FP + FN; % directed
    end
    [F1_best, ib] = max(F1); thr_best = thrs(ib);
    Prec_best = Prec(ib); Rec_best = Rec(ib); SHD_best = SHD(ib);

    % Top-E
    [~, ord] = sort(s, 'descend'); pick = false(size(s));
    pick(ord(1:min(E_true, numel(s)))) = true;
    TP_topE  = sum(pick & (y==1));
    Prec_topE = TP_topE / max(1, E_true);
    Rec_topE  = TP_topE / max(1, Ppos);

    % Summary
    fprintf('\n===== Network reconstruction (posterior probs) =====\n');
    fprintf('AUC-PR     : %.4f\n', AUC_PR_final);
    fprintf('AUROC      : %.4f\n', AUROC_final);
    fprintf('Best F1    : %.4f at thr=%.3f (Prec=%.3f, Rec=%.3f)\n', F1_best, thr_best, Prec_best, Rec_best);
    fprintf('SHD@BestF1 : %.0f (directed)\n', SHD_best);
    fprintf('Top-E hits : %d / %d  (Prec@E=%.3f, Rec@E=%.3f)\n', TP_topE, E_true, Prec_topE, Rec_topE);

    % Plots
    figure('Name','PR curve');
    plot(PRf.rec, PRf.prec, '-', 'LineWidth', 2); grid on;
    xlabel('Recall'); ylabel('Precision'); ylim([0,1]); xlim([0,1]);
    title(sprintf('Precision-Recall  (AUC-PR = %.4f)', AUC_PR_final));

    figure('Name','ROC curve');
    plot(ROCf.fpr, ROCf.tpr, '-', 'LineWidth', 2); grid on; hold on;
    plot([0 1],[0 1],'--'); hold off; xlabel('FPR'); ylabel('TPR');
    title(sprintf('ROC  (AUROC = %.4f)', AUROC_final)); xlim([0,1]); ylim([0,1]);

    figure('Name','F1 vs threshold');
    plot(thrs, F1, '-', 'LineWidth', 1.5); hold on;
    plot(thr_best, F1_best, 'o', 'MarkerSize', 6); hold off; grid on;
    xlabel('threshold'); ylabel('F1'); title('F1 vs threshold');

    figure('Name','SHD vs threshold');
    plot(thrs, SHD, '-', 'LineWidth', 1.5); grid on;
    xlabel('threshold'); ylabel('SHD (directed)'); title('Structural Hamming Distance vs threshold');

    % Running AUCها
    if ~isempty(adj_samples) && size(adj_samples,3) >= 1
        Skeep = size(adj_samples,3);
        runAUC_PR = nan(Skeep,1); runAUROC = nan(Skeep,1);
        for sidx = 1:Skeep
            pm = mean(adj_samples(:,:,1:sidx), 3);
            runAUC_PR(sidx) = compute_AUC_PR_from_matrix(labelsM, pm);
            runAUROC(sidx)  = compute_AUC_ROC_from_matrix(labelsM, pm);
        end
        figure('Name','Running AUC-PR'); plot(1:Skeep, runAUC_PR, '-o'); grid on;
        xlabel('kept samples'); ylabel('AUC-PR'); title('Running AUC-PR over kept samples');

        figure('Name','Running AUROC'); plot(1:Skeep, runAUROC, '-o'); grid on;
        xlabel('kept samples'); ylabel('AUROC'); title('Running AUROC over kept samples');
    end

    % Save
    try
        save(save_filename, 'edge_post','adj_samples','samples_kept','trace_K','trace_AUC','accept_counts',...
            'AUC_PR_final','AUROC_final','F1_best','thr_best','Prec_best','Rec_best','SHD_best','TP_topE','Prec_topE','Rec_topE','true_adj','-v7.3');
        fprintf('Results & metrics saved to %s\n', save_filename);
    catch
        warning('Could not save results to %s', save_filename);
    end
else
    warning('true_adj is all zeros; skipping accuracy plots.');
end

%% ==================== Supporting functions ====================
function M = pick_matrix_from_struct(S)
    M = [];
    cand = {'Y','data','D','data_on_original','data_off_original','data_on','data_off'};
    for k=1:numel(cand)
        if isfield(S, cand{k}) && ismatrix(S.(cand{k})) && ~isscalar(S.(cand{k}))
            M = S.(cand{k}); return;
        end
    end
    % fallback: اولین ماتریس غیر اسکالر
    fn = fieldnames(S);
    for k=1:numel(fn)
        V = S.(fn{k});
        if ismatrix(V) && ~isscalar(V)
            M = V; return;
        end
    end
end

function [data_on,data_off] = PREPARE_THE_YEAST_DATA(data_on_original,data_off_original)
    % remove washing periods (drop first column)
    data_on  = data_on_original(:,2:end);
    data_off = data_off_original(:,2:end);

    [n,m_1] = size(data_on); %#ok<NASGU>
    [~,m_2] = size(data_off);

    % Merge
    data = [data_on, data_off];

    % Combine all genes in one vector (generalized to n genes)
    VEC = [];
    for i=1:size(data,1)
        VEC = [VEC, data(i,:)]; %#ok<AGROW>
    end

    % Global z-score
    data = (data - mean(VEC)) / std(VEC);

    % Subdivide
    data_on  = data(:,1:m_1);
    data_off = data(:,(m_1+1):(m_1+m_2));
end

function [Yg, X_by_t] = build_node_design(Y, g, parents)
    [~, Tall] = size(Y);
    if isempty(parents)
        X_by_t = ones(1, Tall-1);
    else
        X_by_t = [ones(1, Tall-1); Y(parents,1:end-1)];
    end
    Yg = Y(g,2:end);
end

function logp = log_marginal_likelihood_node(Y, g, parents, Vg_full, sigma2, delta_inv)
    [Yg, X_by_t] = build_node_design(Y, g, parents);
    Vg = Vg_full(2:end);
    if isempty(Vg), logp = 0; return; end
    K = max(Vg);
    delta = 1/delta_inv;
    logp = 0;
    for k=1:K
        idx = find(Vg==k);
        nk = length(idx); if nk==0, continue; end
        Xk = X_by_t(:, idx)'; yk = Yg(idx)';
        p  = size(Xk,2);
        prior_prec = delta * eye(p);
        post_prec  = prior_prec + (1/sigma2) * (Xk' * Xk);
        [Rpost, flag] = chol(post_prec);
        if flag~=0, post_prec = post_prec + 1e-8*eye(size(post_prec)); Rpost = chol(post_prec); end
        logdet_post = 2 * sum(log(diag(Rpost)));
        [Rprior, flag2] = chol(prior_prec);
        if flag2~=0, prior_prec = prior_prec + 1e-8*eye(size(prior_prec)); Rprior = chol(prior_prec); end
        logdet_prior = 2 * sum(log(diag(Rprior)));
        rhs     = (1/sigma2) * (Xk' * yk);
        mu_post = Rpost \ (Rpost' \ rhs);
        quad    = (yk' * yk) / sigma2 - (rhs' * mu_post);
        term = -0.5 * ( nk*log(2*pi*sigma2) + logdet_prior - logdet_post + quad );
        logp = logp + term;
    end
end

function [M_new, accept] = propose_parents_and_accept(g, Y, M_old, Vg_full, sigma2, delta_inv, F)
    N = size(Y,1);
    cand_sets = {};
    % remove
    if ~isempty(M_old)
        for i=1:length(M_old), cand_sets{end+1} = setdiff(M_old, M_old(i)); end %#ok<AGROW>
    end
    % add
    if length(M_old) < F
        for p=1:N
            if p~=g && ~ismember(p, M_old)
                cand_sets{end+1} = sort([M_old p]); %#ok<AGROW>
            end
        end
    end
    % swap
    if ~isempty(M_old)
        for i=1:length(M_old)
            for q=1:N
                if q~=g && ~ismember(q, M_old)
                    tmp = M_old; tmp(tmp==M_old(i)) = q;
                    cand_sets{end+1} = sort(tmp); %#ok<AGROW>
                end
            end
        end
    end
    if isempty(cand_sets), M_new = M_old; accept = false; return; end
    idx = randi(length(cand_sets)); M_prop = cand_sets{idx};

    logp_old = log_marginal_likelihood_node(Y, g, M_old,  Vg_full, sigma2, delta_inv);
    logp_prp = log_marginal_likelihood_node(Y, g, M_prop, Vg_full, sigma2, delta_inv);
    log_acc = (logp_prp - logp_old); % prior یکنواخت
    if log(rand) < log_acc, M_new = M_prop; accept = true; else, M_new = M_old; accept = false; end
end

function [V, accepted] = M1_move_full(Y, g, parents, Vg_full, sigma2, delta_inv)
    V = Vg_full; accepted = false;
    t = randi([2, size(Y,2)]);
    old = V(t); K = max(V(2:end));
    choices = [1:K, K+1]; choices(choices==old) = [];
    prop = choices(randi(length(choices)));
    Vprop = V; Vprop(t) = prop;
    logp_old = log_marginal_likelihood_node(Y, g, parents, V,     sigma2, delta_inv);
    logp_prp = log_marginal_likelihood_node(Y, g, parents, Vprop, sigma2, delta_inv);
    if log(rand) < (logp_prp - logp_old)
        V = Vprop; accepted = true; [~, ~, newlabs] = unique(V(2:end),'stable'); V(2:end) = newlabs;
    end
end

function [V, accepted] = M2_move_full(Y, g, parents, Vg_full, sigma2, delta_inv)
    V = Vg_full; accepted = false; T = size(Y,2);
    t1 = randi([2,T]); t2 = randi([2,T]); if t1>t2, [t1,t2]=deal(t2,t1); end
    labs = unique(V(2:end)); labs = labs(:)'; choices = [labs, max(labs)+1];
    choices(choices==V(t1)) = []; prop_label = choices(randi(length(choices)));
    Vprop = V; Vprop(t1:t2) = prop_label;
    logp_old = log_marginal_likelihood_node(Y, g, parents, V,     sigma2, delta_inv);
    logp_prp = log_marginal_likelihood_node(Y, g, parents, Vprop, sigma2, delta_inv);
    if log(rand) < (logp_prp - logp_old)
        V = Vprop; accepted = true; [~, ~, newlabs] = unique(V(2:end),'stable'); V(2:end) = newlabs;
    end
end

function [V, Knew, accepted] = EA_move_full(Y, g, parents, Vg_full, Kcurr, sigma2, delta_inv, KMAX)
    V = Vg_full; accepted = false; Knew = Kcurr;
    if rand < 0.5 && Kcurr < KMAX
        Vsub = V(2:end); labels = unique(Vsub); cand = labels(randi(length(labels)));
        idx = find(Vsub==cand); if length(idx) < 2, return; end
        mask = rand(size(idx)) > 0.5; if all(mask) || ~any(mask), mask(1)=~mask(1); end
        idx_new = idx(mask); Vprop = V; newlabel = max(V(2:end))+1; Vprop(1+idx_new) = newlabel;
        logp_old = log_marginal_likelihood_node(Y,g,parents,V,     sigma2, delta_inv);
        logp_prp = log_marginal_likelihood_node(Y,g,parents,Vprop, sigma2, delta_inv);
        if log(rand) < (logp_prp - logp_old)
            V = Vprop; Knew = Kcurr+1; accepted = true; [~, ~, newlabs] = unique(V(2:end),'stable'); V(2:end) = newlabs;
        end
    else
        Vsub = V(2:end); labels = unique(Vsub); if length(labels) < 2, return; end
        perm = labels(randperm(length(labels))); l1 = perm(1); l2 = perm(2);
        Vprop = V; Vprop(Vprop==l2) = l1; [~, ~, newlabs] = unique(Vprop(2:end),'stable'); Vprop(2:end) = newlabs;
        logp_old = log_marginal_likelihood_node(Y,g,parents,V,     sigma2, delta_inv);
        logp_prp = log_marginal_likelihood_node(Y,g,parents,Vprop, sigma2, delta_inv);
        if log(rand) < (logp_prp - logp_old), V = Vprop; Knew = max(1,Kcurr-1); accepted = true; end
    end
end

function [Vnew, accepted] = inclusion_exclusion_move_full(Y, g, parents, Vg_full, sigma2, delta_inv)
    V = Vg_full; accepted = false; T = size(Y,2);
    if T >= 3
        t = randi([3, T-1]);
        if V(t-1) == V(t+1) && V(t) ~= V(t-1)
            Vprop = V; Vprop(t) = V(t-1);
            logp_old = log_marginal_likelihood_node(Y,g,parents,V,     sigma2, delta_inv);
            logp_prp = log_marginal_likelihood_node(Y,g,parents,Vprop, sigma2, delta_inv);
            if log(rand) < (logp_prp - logp_old), Vnew = Vprop; accepted = true; return; end
        end
    end
    runs = find_runs(V(2:end)); longruns = runs([runs.len] >= 2);
    if isempty(longruns), Vnew = V; return; end
    r = longruns(randi(length(longruns))); mid = r.start + floor((r.len)/2);
    Vprop = V; newlabel = max(V(2:end))+1; Vprop(1+mid) = newlabel;
    logp_old = log_marginal_likelihood_node(Y,g,parents,V,     sigma2, delta_inv);
    logp_prp = log_marginal_likelihood_node(Y,g,parents,Vprop, sigma2, delta_inv);
    if log(rand) < (logp_prp - logp_old), Vnew = Vprop; accepted = true; else, Vnew = V; end
end

function [Vnew, Knew, acc_b, acc_d] = birth_death_move_full(Y, g, parents, Vg_full, Kcurr, sigma2, delta_inv, KMAX)
    V = Vg_full; acc_b = false; acc_d = false; Knew = Kcurr;
    if rand < 0.5 && Kcurr < KMAX
        Vsub = V(2:end); labels = unique(Vsub); cand = labels(randi(length(labels)));
        idx = find(Vsub==cand); if length(idx) < 2, Vnew = V; return; end
        cutpos = idx(randi(length(idx)-1)); tosplit = idx(idx>cutpos); if isempty(tosplit), Vnew = V; return; end
        Vprop = V; newlabel = max(V(2:end))+1; Vprop(1+tosplit) = newlabel;
        logp_old = log_marginal_likelihood_node(Y,g,parents,V,     sigma2, delta_inv);
        logp_prp = log_marginal_likelihood_node(Y,g,parents,Vprop, sigma2, delta_inv);
        if log(rand) < (logp_prp - logp_old)
            Vnew = Vprop; Knew = Kcurr+1; acc_b = true; [~, ~, newlabs] = unique(Vnew(2:end),'stable'); Vnew(2:end) = newlabs; return;
        else, Vnew = V; return; end
    else
        Vsub = V(2:end); labels = unique(Vsub); if length(labels) < 2, Vnew = V; return; end
        seq = Vsub; adj_pairs = [];
        for t=2:length(seq), if seq(t) ~= seq(t-1), adj_pairs = [adj_pairs; seq(t-1), seq(t)]; end, end %#ok<AGROW>
        if isempty(adj_pairs), Vnew = V; return; end
        pick = adj_pairs(randi(size(adj_pairs,1)), :);
        Vprop = V; Vprop(Vprop==pick(2)) = pick(1);
        [~, ~, newlabs] = unique(Vprop(2:end),'stable'); Vprop(2:end) = newlabs;
        logp_old = log_marginal_likelihood_node(Y,g,parents,V,     sigma2, delta_inv);
        logp_prp = log_marginal_likelihood_node(Y,g,parents,Vprop, sigma2, delta_inv);
        if log(rand) < (logp_prp - logp_old), Vnew = Vprop; Knew = max(1,Kcurr-1); acc_d = true; return;
        else, Vnew = V; return; end
    end
end

function runs = find_runs(vec)
    n = length(vec); runs = struct('val',{},'start',{},'len',{});
    if n==0, return; end
    cur = vec(1); st=1; len=1; idx=1;
    for i=2:n
        if vec(i)==cur, len=len+1;
        else
            runs(idx).val = cur; runs(idx).start = st; runs(idx).len = len; idx=idx+1;
            cur = vec(i); st = i; len = 1;
        end
    end
    runs(idx).val = cur; runs(idx).start = st; runs(idx).len = len;
end

function [Vnew, Anew] = sample_hmm_ffbs(Y, g, parents, Vcurr_full, Wk, sigma2, Aprev, alpha_trans, sticky_kappa)
    sigma2 = sigma2(1);
    [Yg, X_by_t] = build_node_design(Y, g, parents);
    Tlen = size(Y,2); S = Tlen - 1;

    Vnew = Vcurr_full;
    K = max([1, max(Vcurr_full(2:end))]);
    p = size(X_by_t,1);
    if length(Wk) < K, for kk=(length(Wk)+1):K, Wk{kk} = zeros(p,1); end, end
    for k=1:K
        if isempty(Wk{k}), Wk{k} = zeros(p,1);
        elseif size(Wk{k},1) ~= p
            tmp = zeros(p,1); ncopy = min(length(Wk{k}), p); tmp(1:ncopy) = Wk{k}(1:ncopy); Wk{k} = tmp;
        end
    end

    log_emis = -Inf(S,K);
    for s=1:S
        xt = X_by_t(:,s)'; y  = Yg(s);
        for k=1:K
            wk = Wk{k}; mu = xt * wk; resid = y - mu;
            log_emis(s,k) = -0.5*( log(2*pi*sigma2) + (resid.^2)/sigma2 );
        end
    end

    if isempty(Aprev) || any(size(Aprev)~=[K K])
        A = ones(K,K)/K;
    else
        oldA = Aprev; oldK = size(oldA,1);
        A = ones(K,K)/K; m = min(K,oldK); A(1:m,1:m) = oldA(1:m,1:m);
        A = A ./ max(sum(A,2),eps);
    end
    logA = log(A + eps); pi0 = ones(1,K)/K; logpi0 = log(pi0 + eps);

    log_alpha = -Inf(S,K); log_alpha(1,:) = logpi0 + log_emis(1,:);
    for s=2:S
        tmp = bsxfun(@plus, log_alpha(s-1,:)', logA); % K x K
        log_alpha(s,:) = log_emis(s,:) + logsumexp(tmp,1);
    end

    z = zeros(S,1);
    v = log_alpha(S,:); v = v - max(v); pvec = exp(v); pvec = pvec / sum(pvec);
    z(S) = sample_discrete(pvec);
    for s=S-1:-1:1
        j = z(s+1);
        logp = log_alpha(s,:)' + logA(:,j);
        logp = logp - max(logp); p = exp(logp); p = p / sum(p);
        z(s) = sample_discrete(p');
    end
    Vnew(2:end) = z'; [~,~,Vnew] = unique(Vnew,'stable'); Knew = max(Vnew); %#ok<NASGU>

    counts = zeros(Knew,Knew);
    for t=1:(Tlen-1), i = Vnew(t); j = Vnew(t+1); counts(i,j) = counts(i,j) + 1; end

    Anew = zeros(Knew,Knew);
    for i=1:Knew
        alpha_vec = alpha_trans * ones(1,Knew) + counts(i,:);
        alpha_vec(i) = alpha_vec(i) + sticky_kappa;
        Anew(i,:) = dirichlet_sample(alpha_vec);
    end
end

function s = logsumexp(a, dim)
    if nargin==1, dim = 1; end
    maxa = max(a,[],dim); s = maxa + log(sum(exp(a - maxa), dim));
end

function idx = sample_discrete(p)
    p = p / (sum(p)+eps); c = cumsum(p); r = rand; idx = find(r <= c, 1, 'first'); if isempty(idx), idx = length(p); end
end

function v = dirichlet_sample(alpha_vec)
    v = gamrnd(alpha_vec, 1); v = v / (sum(v) + eps);
end

function [AUC, PR] = compute_AUC_PR_from_matrix(trueM, scoreM)
    true_vec  = trueM(:);
    score_vec = scoreM(:);
    [~, order] = sort(score_vec, 'descend');
    t_sorted = true_vec(order);
    tp = cumsum(t_sorted==1); fp = cumsum(t_sorted==0);
    prec = tp ./ max(1, tp+fp); rec  = tp / max(1, sum(true_vec==1));
    AUC = 0; for i=2:length(rec), AUC = AUC + (rec(i)-rec(i-1)) * prec(i); end
    PR.prec = prec; PR.rec = rec;
end

function [AUROC, ROC] = compute_AUC_ROC_from_matrix(trueM, scoreM)
    true_vec  = trueM(:);
    score_vec = scoreM(:);
    [~, order] = sort(score_vec, 'descend');
    t_sorted = true_vec(order);
    tp = cumsum(t_sorted==1); fp = cumsum(t_sorted==0);
    P = sum(true_vec==1); N0 = sum(true_vec==0);
    tpr = tp / max(1,P); fpr = fp / max(1,N0);
    tpr = [0; tpr]; fpr = [0; fpr];
    AUROC = trapz(fpr, tpr);
    ROC.tpr = tpr; ROC.fpr = fpr;
end
