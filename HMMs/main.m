function main()

    clc; clear; close all;

    %% ---------------- Load data ----------------
    if ~isfile('data_on_original.mat') || ~isfile('data_off_original.mat')
        error('Both data_on_original.mat and data_off_original.mat must be in the same folder as main.m');
    end

    load data_on_original.mat   % should contain variable: data_on_original
    load data_off_original.mat  % should contain variable: data_off_original

    % --- Prepare data
    [data_on, data_off] = PREPARE_THE_YEAST_DATA(data_on_original, data_off_original);

    %% ---------------- Inference settings ----------------
    steps            = 10000;     % تعداد iteration ها
    step_iterations  = 5;       % سایز batch داخلی
    lambda_snr       = 1;        % پارامتر کنترل sparsity
    nue_var          = 1;        % پارامتر نویز
    K_VEC            = 1:5;     % حداکثر تعداد states

    %% ---------------- Run inference ----------------
    fprintf('Running cpBGe_full inference ...\n');
    Results = cpBGe_full_two(data_on, data_off, steps, step_iterations, lambda_snr, nue_var, K_VEC);

    %% ---------------- True adjacency (ground truth) ----------------
    N = size(data_on,1);
    true_adj = zeros(N);
    if N==5
        true_adj(1,2)=1; true_adj(2,4)=1; true_adj(2,3)=1;
        true_adj(3,5)=1; true_adj(3,1)=1; true_adj(3,4)=1;
        true_adj(4,2)=1; true_adj(5,1)=1;
    else
        warning('true_adj not provided for N~=5, using zeros.');
    end

    %% ---------------- Evaluation metrics ----------------
    edge_post = Results.edge_post;
    [AUC_PR, PR]   = compute_AUC_PR_from_matrix(true_adj, edge_post);
    [AUROC, ROC]   = compute_AUC_ROC_from_matrix(true_adj, edge_post);

    % threshold sweep
    thrs = 0:0.01:1;
    F1   = zeros(size(thrs));
    SHD  = zeros(size(thrs));
    for i=1:length(thrs)
        est_adj = edge_post >= thrs(i);
        [Prec, Rec, F1(i)] = compute_prec_rec_F1(true_adj, est_adj);
        SHD(i) = sum(sum(xor(true_adj, est_adj)));
    end
    [F1_best, idx_best] = max(F1);
    thr_best   = thrs(idx_best);

    fprintf('\n===== Evaluation Summary =====\n');
    fprintf('AUC-PR     : %.4f\n', AUC_PR);
    fprintf('AUROC      : %.4f\n', AUROC);
    fprintf('Best F1    : %.4f at thr=%.2f\n', F1_best, thr_best);
    fprintf('===============================\n');

    %% ---------------- Plots ----------------
    % PR curve
    figure; plot(PR.rec, PR.prec, '-','LineWidth',2); grid on;
    xlabel('Recall'); ylabel('Precision'); title(sprintf('PR Curve (AUC=%.3f)', AUC_PR));
    xlim([0 1]); ylim([0 1]);

    % ROC curve
    figure; plot(ROC.fpr, ROC.tpr, '-','LineWidth',2); grid on; hold on;
    plot([0 1],[0 1],'--k'); hold off;
    xlabel('FPR'); ylabel('TPR'); title(sprintf('ROC Curve (AUROC=%.3f)', AUROC));
    xlim([0 1]); ylim([0 1]);

    % F1 vs threshold
    figure; plot(thrs,F1,'-','LineWidth',2); hold on;
    plot(thr_best,F1_best,'ro'); hold off; grid on;
    xlabel('Threshold'); ylabel('F1 score');
    title('F1 vs Threshold');

    % SHD vs threshold
    figure; plot(thrs,SHD,'-','LineWidth',2); grid on;
    xlabel('Threshold'); ylabel('SHD');
    title('Structural Hamming Distance vs Threshold');

    % True vs Estimated adjacency
    figure;
    subplot(1,2,1); imagesc(true_adj); colorbar; title('True Adjacency');
    subplot(1,2,2); imagesc(edge_post >= thr_best); colorbar;
    title(sprintf('Estimated (thr=%.2f)',thr_best));
    figure;
    subplot(2,1,1);
    plot(Results.Trace.log_score);
    xlabel('Iteration'); ylabel('Log-Score');
    title('Trace of Log-Likelihood');
    
    subplot(2,1,2);
    plot(Results.Trace.edge_count);
    xlabel('Iteration'); ylabel('Number of Edges');
    title('Trace of Edge Counts');


end

%% -------- Helper metrics --------
function [Prec, Rec, F1] = compute_prec_rec_F1(trueM, estM)
    tp = sum((trueM==1) & (estM==1),'all');
    fp = sum((trueM==0) & (estM==1),'all');
    fn = sum((trueM==1) & (estM==0),'all');
    Prec = tp / max(1,tp+fp);
    Rec  = tp / max(1,tp+fn);
    F1   = 2*Prec*Rec / max(1e-8,(Prec+Rec));
end

function [AUC, PR] = compute_AUC_PR_from_matrix(trueM, scoreM)
    true_vec  = trueM(:); score_vec = scoreM(:);
    [~, order]= sort(score_vec,'descend');
    t_sorted  = true_vec(order);
    tp = cumsum(t_sorted==1); fp = cumsum(t_sorted==0);
    prec = tp ./ max(1,tp+fp); rec = tp / max(1,sum(true_vec==1));
    AUC = trapz(rec,prec);
    PR.prec = prec; PR.rec = rec;
end

function [AUROC, ROC] = compute_AUC_ROC_from_matrix(trueM, scoreM)
    true_vec = trueM(:); score_vec = scoreM(:);
    [~, order] = sort(score_vec,'descend');
    t_sorted = true_vec(order);
    tp = cumsum(t_sorted==1); fp = cumsum(t_sorted==0);
    P = sum(true_vec==1); N0 = sum(true_vec==0);
    tpr = tp/max(1,P); fpr = fp/max(1,N0);
    AUROC = trapz(fpr,tpr);
    ROC.tpr = tpr; ROC.fpr = fpr;
end
