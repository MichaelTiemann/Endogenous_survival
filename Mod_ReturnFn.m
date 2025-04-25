function F = Mod_ReturnFn(n,aprime,a,h,y,agej,Jr,kappa_j,r,wp,y_pen,sigma,gamma,nu_shift)
%INPUT ARGUMENTS
% n:      Labor supply,             decision variable
% aprime: Next-period assets,       endogenous state choice
% a:      Current assets,           endogenous state
% h:      Health status,            exogenous state (Markov)
% y:      Labor productivity shock, exogenous state (Markov)
% agej:   Age

F=-Inf;

if abs(h-2)<1e-6
    % Dead
    F = 0;
    return
end

wage_penalty = -inf; %hopefully gives error if not overwritten
if abs(h-0)<1e-6
    % Unhealthy
    wage_penalty = wp;
elseif abs(h-1)<1e-6
    % Healthy
    wage_penalty = 0;
end

if agej<Jr
    % Working age
    wage = exp(kappa_j+y)*(1-wage_penalty);
    cons = (1+r)*a+wage*n-aprime;
else
    % Retired
    cons = (1+r)*a+y_pen-aprime;
end

if cons>0
    F = cons^(1-sigma)/(1-sigma)-nu_shift*n^(1+1/gamma)/(1+1/gamma);
end

end %end function