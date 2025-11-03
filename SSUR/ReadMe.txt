
SUPPLEMENTARY MATERIAL - MATLAB CODE

Exact Bayesian posterior inference for sparse seemingly unrelated regression (SSUR) models

Matlab code written by

A. SALAM and M. GRZEGORCZYK
Groningen University
Netherlands (NL)
Email: m.a.grzegorczyk@rug.nl

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

There are three subfolders:
- TOY
- mTOR_LOOCV 
- mTOR_SCORES

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
SUBFOLDER TOY
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
The functions in 'TOY' deal with a very simple toy example.

Contents of the folder

% One model implementation (=the proposed (1,1) model)
M_SCORES_11.m

% Monte Carlo function for approximating 'lambda'
MONT_CARLO_lambda.m

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% ONE MAIN FUNCTION
- SCRIPT_TOY.m

1. Open and read the comments in
SCRIPT_TOY.m

By default the command
SCRIPT_TOY()
will generate a simple toy data set
and then run a RJMCMC simulation with the proposed (1,1) model
and output the inferred interaction scores


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
SUBFOLDER mTOR-LOOCV
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
The functions in 'mTOR_LOOCV' can be used to reproduce 
- Figure 2 of the main paper 
- Figure 5 of the supplementary paper

Contents of the folder

% Two mTOR data matrices
data_mTOR_1.mat
data_mTOR_2.mat

% Six model implementations
M_00.m
M_01.m
M_10.m
M_11.m
M_D.m
M_S.m

% Monte Carlo function for approximating 'lambda'
MONT_CARLO_lambda.m

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% TWO MAIN FUNCTIONS
- SCRIPT_CV.m
- SCRIPT_MAKE_PLOTS.m


1. Open and read the comments in
SCRIPT_CV.m

By default the command
SCRIPT_CV()
will pre-process the mTOR data
and then apply leave-one-out-cross-validation (LOOCV)
but with 1000 RJMCMC iterations only

To reproduce our results, set: 
n_iterations = 100000; % in line 73 


When running 
SCRIPT_CV()
six result files will be generated and saved as
OUT_00.mat
OUT_01.mat
OUT_10.mat
OUT_11.mat
OUT_D.mat
OUT_S.mat

2. Call
SCRIPT_CV()
to load the result files and to generate the two figures




%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
SUBFOLDER mTOR-SCORES
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
The functions in 'mTOR_SCORES' can be used 
to compute the interaction scores for the mTOR data.

Contents of the folder

% Two mTOR data matrices
data_mTOR_1.mat
data_mTOR_2.mat

% Six model implementations
M_SCORES_00.m
M_SCORES_01.m
M_SCORES_10.m
M_SCORES_11.m
M_SCORES_D.m
M_SCORES_S.m

% Monte Carlo function for approximating 'lambda'
MONT_CARLO_lambda.m

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% MAIN FUNCTION
- SCRIPT_SCORES.m


1. Open and read the comments in
SCRIPT_SCORES.m

By default the command
SCRIPT_SCORES()
will pre-process the mTOR data
and then run for each model a short RJMCMC simulation
with 1000 iterations only

To follow our settings, use: 
n_iterations = 100000; % in line 73 

