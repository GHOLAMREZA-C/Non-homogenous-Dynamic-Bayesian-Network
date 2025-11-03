
function SCRIPT_CV()

% Load the two mTOR data matrices

load('data_mTOR_1','data_mTOR_1') % 11-by-10
load('data_mTOR_2','data_mTOR_2') % 11-by-10

% Merge the two data sets 

data = [data_mTOR_1,data_mTOR_2]; % 11-by-20

% and zscore standardize (so that rows have mean 0 and variance 1)

data = zscore(data')';

% Then separate the data again:

data_mTOR_1 = data(:,1:10);
data_mTOR_2 = data(:,11:20);


% Both data matrices are 11-by-10 matrices 
% 11 phosporylation sites (rows = phosphorylation sites)
% have been measured at 10 non-equidistant time points (columns = time points)


% The proteins and phosporylation sites are
% 01. IR-beta at pY1146	 (insulin receptor beta)
% 02. IRS1    at pS636	 (insulin receptor substrate 1)
% 03. AMPK    at pT172	 (AMP-dependent protein kinase)
% 04. TSC2    at pS1387	 (tuberous sclerosis 2 protein)
% 05. AKT     at pT308	 (protein kinase B)
% 06. AKT     at pS473	 (protein kinase B)
% 07. mTOR    at pS2448	 (mammalian target of rapamycin)
% 08. mTOR    at pS2481	 (mammalian target of rapamycin)
% 09. p70-S6K at pT389	 (ribosomal protein S6 kinase beta-1)
% 10. PRAS40  at pS183	 (proline-rich AKT/PKB substrate 40 kDa)
% 11. PRAS40  at pT246	 (proline-rich AKT/PKB substrate 40 kDa)


% Shift the two data sets separately
% Lag between responses and covariates is set equal to 1

data_mTOR_1_res = data_mTOR_1(:,2:end);     % Remove first observation 
data_mTOR_1_cov = data_mTOR_1(:,1:(end-1)); % Remove last observation 

data_mTOR_2_res = data_mTOR_2(:,2:end);     % Remove first observation 
data_mTOR_2_cov = data_mTOR_2(:,1:(end-1)); % Remove last observation 

% Then merge the covariate data:

% COVARIATE DATA (11-by-18)
data_mTOR_cov = [data_mTOR_1_cov,data_mTOR_2_cov];

% and merge the response data:

% RESPONSE DATA (11-by-18)
data_mTOR_res = [data_mTOR_1_res,data_mTOR_2_res];

% SUMMARY 
% After preprocessing, we have:
% S=11 responses    (phosphorylation sites)
% N=11 covariates   (phospyrylation sites with time lag 1)
% T=18 data points  (we lost one data point per data set)

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Number of RJMCMC iterations
% We have used 
% n_iterations = 100000;

% To reduce computational time, let's here reduce to:
n_iterations = 1000; % (much too short!!!)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Hyperparameters for Wishart prior on W  = SIGMA^{-1}
[S,~] = size(data_mTOR_res); % S = no. of responses
alpha = 1*(S+2);             % defaut degrees of freedom (wishart prior)
V_Mat = (alpha-S-1)*eye(S);  % default scale matrix (Wishart prior)


% PERFORM MONTE CARLO APPROXIMATION TO SPECIFY THE PARAMETER 'lambda'
n_rep = 10000;
[lambda] = MONTE_CARLO_lambda(V_Mat, alpha, n_rep);

% Prior of the covariate-response interaction regression coefficients
% are N(0,lambda) distributions

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% PERFORM LEAVE ONE OUT CROSS VALIDATION (LOOCV)

% For storing the model-specific results
OUT_11 = []; % proposed model (1,1) 
OUT_01 = []; % model (0,1)
OUT_10 = []; % model (1,0)
OUT_00 = []; % baseline model (0,0)
OUT_D  = []; % dynamic Bayesian network
OUT_S  = []; % static  Bayesian network

% Loop through the 18 observations
for i=1:18
    
    [i,18] % print into Command Window to monitor progress
    indices    = 1:18; % take all observations
    indices(i) = [];   % remove observation i 

    DY = data_mTOR_res(:,indices); % response data
    DX = data_mTOR_cov(:,indices); % covariate data

    DY_tilde = data_mTOR_res(:,i); % left out response  for validation
    DX_tilde = data_mTOR_cov(:,i); % left out covariate for validation

    [pred_prob_11,~,~] = M_11(V_Mat, alpha, lambda, DY, DX, n_iterations, DY_tilde, DX_tilde); 
    OUT_11             = [OUT_11;pred_prob_11];
    
    [pred_prob_01,~,~] = M_01(V_Mat, alpha, lambda, DY, DX, n_iterations, DY_tilde, DX_tilde);  
    OUT_01             = [OUT_01;pred_prob_01];
    
    [pred_prob_10,~,~] = M_10(V_Mat, alpha, lambda, DY, DX, n_iterations, DY_tilde, DX_tilde); 
    OUT_10             = [OUT_10;pred_prob_10];
    
    [pred_prob_00,~,~] = M_00(V_Mat, alpha, lambda, DY, DX, n_iterations, DY_tilde, DX_tilde);  
    OUT_00             = [OUT_00;pred_prob_00];
    
    [pred_prob_S,~,~]  = M_S(V_Mat, alpha, lambda, DY, DX, n_iterations, DY_tilde, DX_tilde); 
    OUT_S              = [OUT_S;pred_prob_S];
    
    [pred_prob_D,~,~]  = M_D(V_Mat, alpha, lambda, DY, DX, n_iterations, DY_tilde, DX_tilde);  
    OUT_D              = [OUT_D;pred_prob_D];
    
end

% OUT(i,:) contains the log likelihoods for left out data point i
% (i=1,..,18)
% 50% of the iterations have been left out (burn-in)

% Estimate the log predictive probability for left out data point i via 
% log(mean(exp(OUT(i,:))))

% or stabilize the computations via the 'trick':
% MAX = max(OUT(i,:));
% log(mean(exp(OUT(i,)-MAX))) + MAX


% Save the six OUT result files
save('OUT_00','OUT_00')
save('OUT_11','OUT_11')
save('OUT_01','OUT_01')
save('OUT_10','OUT_10')
save('OUT_D','OUT_D')
save('OUT_S','OUT_S')




return




