%% Endogenous survival rate that depends on health state
% The purpose of this example is to set up a simple life-cycle model with
% two exogenous shocks: a shock to health and a shock to labor
% productivity. Health affects labor earnings but also the survival rate

clear,clc,close all,format long g
% Laptop
myf = 'C:\Users\aledi\Documents\GitHub\VFIToolkit-matlab';
% Desktop
%myf = 'C:\Users\aledi\OneDrive\Documents\GitHub\VFIToolkit-matlab';
addpath(genpath(myf))
% Add cpu-specific functions
%addpath('cpu')

%% How does VFI Toolkit think about this?
% Ordering of variables: (aprime,a,h,y)
% No d variables
% 1 Endogenous state variable: aprime, a (assets) 
% 2 Exogenous shock: h (health) and y (productivity). The two shocks are
% combined in z=[h,y]. The transition probabilities of h depends on age,
% transition probabilities of y do NOT depend on age
% No permanent types PT

%% Set parameters

% --- Demographics
start_age = 25;
last_age  = 100;
Params.J  = (last_age-start_age+1)/2; % =38, Number of period in life-cycle
Params.agej = 1:1:Params.J; % Is a vector of all the agej: 1,2,3,...,J
Params.Jr   = 21;
work_age    = (1:1:Params.Jr-1)'; % 1,2,..,Jr-1 where Jr-1 = last working age

% --- Grid sizes to use
n_d     = 0;        % Decision variables
n_a     = 301;      % endogenous state: Asset holdings 
n_z     = [3,7];    % Exogenous state: health (0=unhealthy,1=healthy,2=dead) and productivity y
N_j     = Params.J; % Number of periods in finite horizon

% --- Remaining parameters
Params.r     = 1.04^2-1; % Net interest rate (one period = 2 years)
Params.sigma = 2;        % CRRA in utility of consumption
Params.rho   = 0.975;    % Labor productivity autocorrelation
Params.sigx  = 0.0289;   % Labor productivity standard deviation
Params.beta  = 0.98;     % Discount factor
Params.repl  = 0.35;     % Replacement rate for pensions

% Deterministic wage profile
Params.zeta0_e1 = 1.165;
Params.zeta1_e1 = 0.0874;
Params.zeta2_e1 = -0.0029;

% Wage penalty for unhealthy (h=0)
Params.wp = 0.4; % college

% Now create age-dependent component of wage, which depends on age j
% Note: lambda in the paper includes also the wage penalty if unhealthy
Params.kappa_j = Params.zeta0_e1*exp(Params.zeta1_e1*(Params.agej-1)+Params.zeta2_e1*(Params.agej-1).^2);

figure
plot(1:1:Params.Jr-1,Params.kappa_j(1:Params.Jr-1))
xlabel('Age')
title('Deterministic component of log(wages)')

% --- Survival probabilities: depend on age j and on health state h=0,1
sj_all = importdata("surv_CL.txt"); % col1 is h=1, col2 is h=0

sj_h0 = sj_all(:,2); % Surv prob if unhealthy
sj_h1 = sj_all(:,1); % Surv prob if healthy

figure
plot(Params.agej,sj_h0)
hold on
plot(Params.agej,sj_h1,'--')
legend('Unhealthy','Healthy','Location','southwest')
xlabel('Age, j')
title('Conditional survival probabilities')

%% Set grids
d_grid = [];
% --- Assets grid
a_min  = 0;
a_max  = 100;
a_grid = a_min+(a_max-a_min)*(linspace(0,1,n_a).^3)';

% --- Health status, semi-exogenous shock
h_grid = [0,1,2]'; % 0=unhealthy, 1=healthy, 2=dead

% Transition matrix for health state
% p_00 is the prob that h'=0 given h=0 (remain unhealthy). It is increasing in age
% p_11 is the prob that h'=1 given h=1 (remain healthy). It is decreasing in age

p_00 = linspace(0.1,0.9,N_j)';
p_11 = linspace(0.4,0.95,N_j)';
p_11 = p_11(end:-1:1);

pi_h = zeros(n_z(1),n_z(1),N_j);
for jj=1:N_j
    %         h=0                  h=1                   h=2
    temp = [sj_h0(jj)*p_00(jj),     sj_h0(jj)*(1-p_00(jj)), 1-sj_h0(jj);
            sj_h1(jj)*(1-p_11(jj)), sj_h1(jj)*p_11(jj),     1-sj_h1(jj);
            0,                      0,                      1          ];
    pi_h(:,:,jj) = temp;
end

% --- Markov shock z to labor productivity
Tauchen_q = 3.0;
[y_grid,pi_y]=discretizeAR1_Tauchen(0.0,Params.rho,Params.sigx,n_z(2),Tauchen_q);

% Labor earnings in last period before retirement. It is the same for
% everyone. Used to determine pension benefits
y_med = y_grid(floor((n_z(2)+1)/2));
Params.y_pen = Params.repl*exp(Params.kappa_j(Params.Jr-1)+y_med);

% --- Combine h and z into single exogenous state z
z_grid = [h_grid;y_grid];

pi_z = zeros(prod(n_z),prod(n_z),N_j);
for jj=1:N_j
    pi_z(:,:,jj) = kron(pi_y,pi_h(:,:,jj));
end

%% Now, create the return function 
DiscountFactorParamNames={'beta'};

ReturnFn=@(aprime,a,h,y,agej,Jr,kappa_j,r,wp,y_pen,sigma)...
    Mod_ReturnFn(aprime,a,h,y,agej,Jr,kappa_j,r,wp,y_pen,sigma);

%% Set options for the toolkit
vfoptions.verbose    = 1; % Just so we can see feedback on progress
simoptions.verbose   = 1;

%% Value function iteration
disp('Test ValueFnIter')
tic;
[V, Policy]=ValueFnIter_Case1_FHorz(n_d,n_a,n_z,N_j,d_grid, a_grid, z_grid, pi_z, ReturnFn, Params, DiscountFactorParamNames, [], vfoptions);
toc

size(V)
disp([n_a,n_z(1),n_z(2),N_j])

size(Policy)
% which is the same as
disp([length(n_a),n_a,n_z(1),n_z(2),N_j])

pol_aprime_ind = squeeze(Policy(1,:,:,:,:));
pol_aprime = a_grid(pol_aprime_ind);
max_aprime = max(pol_aprime,[],'all');

figure
plot(a_grid,a_grid,'--')
hold on
plot(a_grid,pol_aprime(:,1,7,15))
hold on
plot(a_grid,pol_aprime(:,2,7,15))
legend('45 line','unhealthy','healthy')

%save temp.mat 

%% Initial distribution of agents at birth (j=1)

% We have to define how agents are at age j=1. We will give them all zero assets.
% State space: a,z,age, where z=[health,productivity]

% All agents start with zero assets, health status from data, and median productivity shock 
% At j=1, we asssume 10% unhealthy, 90% healthy and 0% dead
jequaloneDist = zeros([n_a,n_z(1),n_z(2)],'gpuArray');
jequaloneDist(1,:,floor((n_z(2)+1)/2)) = [0.1,0.9,0];

AgeWeightsParamNames={'ageweights'};
Params.ageweights=ones(N_j,1)/N_j;

StationaryDist=StationaryDist_FHorz_Case1(jequaloneDist,AgeWeightsParamNames,Policy,n_d,n_a,n_z,N_j,pi_z,Params,simoptions);

size(StationaryDist)
disp([n_a,n_z(1),n_z(2),N_j])

mu_a = sum(StationaryDist,[2,3,4]);

figure
plot(a_grid,mu_a)

%% FnsToEvaluate
% n,f: Two decision variables d1 and d2
% aprime and a: Endogenous state (tomorrow and today)
% h: Health state, shock z1
% y: Labor productiuvity, shock z2
FnsToEvaluate.assets = @(aprime,a,h,y) a; % a is the current asset holdings
FnsToEvaluate.income = @(aprime,a,h,y,agej,Jr,kappa_j,wp,y_pen) Mod_IncomeFn(aprime,a,h,y,agej,Jr,kappa_j,wp,y_pen);

% %--- Conditional restrictions. Must return either 0 or 1
condres.alive = @(aprime,a,h,y) (h==0 || h==1);
condres.h0 = @(aprime,a,h,y) (h==0); % unhealthy
condres.h1 = @(aprime,a,h,y) (h==1); % healthy
condres.alive = @(aprime,a,h,y) (h==0 || h==1);
condres.dead  = @(aprime,a,h,y) (h==2);

% Add additional field to simoptions
simoptions.conditionalrestrictions = condres;

%% Calculate the life-cycle profiles

AgeStats=LifeCycleProfiles_FHorz_Case1(StationaryDist,Policy,FnsToEvaluate,Params,[],n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,simoptions);
% By default, this includes both the 'grouped' statistics, like
% AgeConditionalStats.earnings.Mean
% Which are calculated across all permanent types of agents.
% And also the 'conditional on permanent type' statistics, like 
% AgeConditionalStats.earnings.patient.Mean

assets_alive = AgeStats.alive.assets.Mean;
assets_dead  = AgeStats.dead.assets.Mean;

figure
plot(1:1:N_j,AgeStats.alive.assets.Mean)
hold on
plot(1:1:N_j,AgeStats.h0.assets.Mean)
hold on
plot(1:1:N_j,AgeStats.h1.assets.Mean)
legend('All','Unhealthy','Healthy','Location','best')
xlabel('Age')
title('Average assets by age')
print('assets_age','-dpng')

figure
plot(1:1:N_j,AgeStats.alive.income.Mean)
hold on
plot(1:1:N_j,AgeStats.h0.income.Mean)
hold on
plot(1:1:N_j,AgeStats.h1.income.Mean)
legend('All','Unhealthy','Healthy','Location','best')
xlabel('Age')
title('Average income by age')
print('income_age','-dpng')