function income = Mod_IncomeFn(aprime,a,h,y,agej,Jr,kappa_j,wp,y_pen)
%INPUT ARGUMENTS
% aprime: Next-period assets,       endogenous state choice
% a:      Current assets,           endogenous state
% h:      Health status,            exogenous state (Markov)
% y:      Labor productivity shock, exogenous state (Markov)
% agej:   Age

wage_penalty = -inf; %hopefully gives error if not overwritten
if h==0
    % Unhealthy
    wage_penalty = wp;
elseif h==1
    % Healthy
    wage_penalty = 0; % No penalty if healthy
end

if agej<Jr
    % Working age
    income = exp(kappa_j+y)*(1-wage_penalty);
else
    % Retired
    income = y_pen;
end


end %end function