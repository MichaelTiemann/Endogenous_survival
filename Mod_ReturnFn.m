function F = Mod_ReturnFn(aprime,a,h,y,agej,Jr,kappa_j,r,wp,y_pen,sigma)
%INPUT ARGUMENTS
% aprime: Next-period assets,       endogenous state choice
% a:      Current assets,           endogenous state
% h:      Health status,            exogenous state (Markov)
% y:      Labor productivity shock, exogenous state (Markov)
% agej:   Age

F=-Inf;

if h==2
    % Dead
    F = 0;
    return
end

wage_penalty = -inf; %hopefully gives error if not overwritten
if h==0
    % Unhealthy
    wage_penalty = wp;
elseif h==1
    % Healthy
    wage_penalty = 0;
end

if agej<Jr
    % Working age
    cons = (1+r)*a+exp(kappa_j+y)*(1-wage_penalty)-aprime;
else
    % Retired
    cons = (1+r)*a+y_pen-aprime;
end

if cons>0
    F = cons^(1-sigma)/(1-sigma);
end

end %end function