function [empl_rate_age] = fun_moments(mu,d1_grid,semiz_grid,pol_n,n_a,n_semiz,n_z,N_j,Names_i)

% (n,f,aprime,a,h,z,age,PT)
% States: a,h,z,age,PT
N_i = numel(Names_i);

n_grid = d1_grid;    % Grid for employment,    n=0,0.5,1.0
h_grid = semiz_grid; % Grid for health status: h=0,1,2

pol_n_val = n_grid(pol_n);

mass_alive_age = squeeze(sum(mu(:, 1:2, :, :, :), [1, 2, 3, 5]));

% 1. Create the 'alive' array of size (n_a, n_semiz, 1)
% Broadcasting over 'n_z' requires matching dimensions
alive = permute(h_grid(:) ~= 2, [3, 1, 2]);
alive = repmat(alive, [n_a, 1, n_z]);

% Preallocate the final result
empl_rate_age = zeros(N_j, 1);

% 2. Vectorize over the (i, j) combinations
for jj = 1:N_j
    empl_rate = 0;
    for ii = 1:N_i
        % Extract the slice for the current (jj, ii)
        n_val = pol_n_val(:, :, :, jj, ii);
        mu_val = mu(:, :, :, jj, ii);
        
        % Calculate condition (n_val > 0.0) & multiply with alive and mu
        empl_rate_matrix = (n_val > 0.0) .* alive .* mu_val;
        
        % Sum across all dimensions (a_c, h_c, z_c)
        empl_rate = empl_rate + sum(empl_rate_matrix, 'all');
    end
    empl_rate_age(jj) = empl_rate;
end

empl_rate_age = empl_rate_age./mass_alive_age;

end %end function
