function [mu,pol_aprime,pol_n] = from_gpu_to_cpu(StatDist,Policy,n_a,n_z,N_j)

% State variables: (a,z1,z2,age) where z1=health, z2=y


% Create stationary distribution
mu = gather(StatDist);

% Create policy function aprime (indexes)
pol_n = gather(squeeze(Policy(1,:,:,:,:)));
pol_aprime = gather(squeeze(Policy(2,:,:,:,:)));

check_sum = sum(mu,"all");
if abs(check_sum-1)>1e-8
    error('Distribution mu does not sum to one!')
end

end %end function