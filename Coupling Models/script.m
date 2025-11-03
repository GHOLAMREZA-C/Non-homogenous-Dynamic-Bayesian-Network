%% --- Load Yeast data (Galactose condition - off) ---
clear; clc;

S = load('data_off_original.mat');
fn = fieldnames(S);
data = S.(fn{1});   % Original data: genes × time points

[N, T] = size(data);
fprintf('Original data: %d genes × %d time points.\n', N, T);

% مدل خودش لگ ۱ رو اعمال می‌کنه، پس داده خام رو میدیم
yeast = data;

%% --- True adjacency ---
true_adj = zeros(5);
true_adj(1,2) = 1;
true_adj(2,4) = 1;
true_adj(2,3) = 1;
true_adj(3,5) = 1;
true_adj(3,1) = 1;
true_adj(3,4) = 1;
true_adj(4,2) = 1;
true_adj(5,1) = 1;

% مثال اجرا (برای تست سریع از V کوچک استفاده کن)
opts = struct();
opts.V = 10000;           % برای تست سریع؛ برای نتایج نهایی بگذار 100000
opts.burn_frac = 0.5;
opts.thin = 10;
opts.F = 3;
opts.p_cp = 0.03;
opts.seed = 75;

% فرض کنیم yeast (N x T) و true_adj (N x N) قبلاً در Workspace تعریف شده‌اند
results = run_models(yeast, true_adj, opts);
