function metropolisFractalParallel(fractalFunc, domain, imgSize, nSteps, params)
% METROPOLISFRACTALPARALLEL Render a fractal using Metropolis-Hastings with parallel chains.
%
% Usage:
%   metropolisFractalParallel()                     % default (Mandelbrot)
%   metropolisFractalParallel(fractalFunc,domain,imgSize,nSteps,params)
%
% Inputs:
%   fractalFunc: function handle intensity = fractalFunc(z, maxIter)
%                (scalar z -> nonnegative scalar intensity). Default: mandelbrotIter.
%   domain: [xmin xmax ymin ymax]. Default [-2 1 -1.5 1.5]
%   imgSize: [H W]. Default [800 1200]
%   nSteps: total number of MH proposals across *all* chains. Default 5e5.
%   params: struct with optional fields:
%       .maxIter (default 500)
%       .sigma (proposal stddev, default 0.02*domain range)
%       .beta (target intensity exponent, default 1.0)
%       .burnInFrac (fraction to discard, default 0.05)
%       .thin (record every thin steps, default 1)
%       .kernelRadius (pixel smoothing radius, default 0)
%       .numChains (parallel chains, default = number of workers or 4)
%       .outFile (filename to save, default 'metropolis_fractal.png')
%
% Notes:
%   - This launches a parallel pool if needed. Make sure Parallel Computing Toolbox is installed.
%   - Each chain runs independently; results are summed at the end.
%   - For very large images / many chains memory use can be high (each worker stores one local accumulator).
%
% Example:
%   metropolisFractalParallel();  % default run (Mandelbrot)
%
%   % faster preview:
%   p = struct('maxIter',200,'numChains',8,'sigma',0.05,'kernelRadius',1,'thin',4,'outFile','preview.png');
%   metropolisFractalParallel([],[-2 1 -1.2 1.2],[600 900],2e5,p);

% ----------------------- Defaults & arguments ---------------------------
if nargin < 1 || isempty(fractalFunc)
    fractalFunc = @(c,maxIt) mandelbrotIter(c,maxIt);
end
if nargin < 2 || isempty(domain)
    domain = [-1.5 .5 -1 1];
end
if nargin < 3 || isempty(imgSize)
    imgSize = [7000 7000];
end
if nargin < 4 || isempty(nSteps)
    nSteps = 2e8;
end
if nargin < 5, params = struct(); end

if ~isfield(params,'maxIter'), params.maxIter = 500; end
if ~isfield(params,'beta'), params.beta = 1.0; end
if ~isfield(params,'burnInFrac'), params.burnInFrac = 0.05; end
if ~isfield(params,'thin'), params.thin = 1; end
if ~isfield(params,'kernelRadius'), params.kernelRadius = 0; end
if ~isfield(params,'outFile'), params.outFile = 'metropolis_fractal.png'; end

% Determine number of chains (parallel workers)
if ~isfield(params,'numChains') || isempty(params.numChains)
    pool = gcp('nocreate');
    if isempty(pool)
        % don't auto-open a pool here; choose a reasonable default
        params.numChains = max(1, feature('numcores')); % will use CPU cores if no pool
    else
        params.numChains = pool.NumWorkers;
    end
end

% proposal sigma default
xrange = domain(2)-domain(1); yrange = domain(4)-domain(3);
if ~isfield(params,'sigma') || isempty(params.sigma)
    params.sigma = 0.02 * max(xrange, yrange);
end

H = imgSize(1); W = imgSize(2);
xmin = domain(1); xmax = domain(2);
ymin = domain(3); ymax = domain(4);

% pixel mapping (row, col) from complex z
mapToPixel = @(z) deal( ...
    min(max(1, round( (imag(z)-ymin) / (ymax-ymin) * (H-1) + 1 )), H), ...
    min(max(1, round( (real(z)-xmin) / (xmax-xmin) * (W-1) + 1 )), W) ...
    );

% kernel for spreading contributions (saves samples needed)
if params.kernelRadius > 0
    r = params.kernelRadius;
    [kx,ky] = meshgrid(-r:r,-r:r);
    kern = exp(-(kx.^2+ky.^2)/(2*(r/1.5)^2));
    kern = kern / sum(kern(:));
else
    r = 0;
    kern = 1;
end

% steps per chain (we interpret nSteps as total across all chains)
numChains = params.numChains;
stepsPerChain = ceil(nSteps / numChains);
burnIn = floor(params.burnInFrac * stepsPerChain);
thin = params.thin;

fprintf('Parallel Metropolis: %d chains × %d steps/chain = %d total (approx)\n', ...
    numChains, stepsPerChain, numChains*stepsPerChain);
fprintf('Image %dx%d, domain [%g %g] x [%g %g], maxIter=%d\n', H, W, xmin, xmax, ymin, ymax, params.maxIter);

% Preallocate cell arrays to collect worker accumulators
countsCell = cell(1,numChains);
sumIntCell = cell(1,numChains);

% Try to ensure a pool exists; if not, create one with numChains workers (best-effort)
try
    pool = gcp('nocreate');
    if isempty(pool)
        parpool('local', min(numChains, feature('numcores')));
    end
catch ME
    warning('Could not (re)start parallel pool: %s\nWill run sequentially.');
    numChains = 1; % fallback to single-threaded
    stepsPerChain = nSteps;
end

% ------------------------- Parallel loop (chains) -----------------------
% Each worker builds its own HxW count and sumIntensity.
parfor chainIdx = 1:numChains
    % local RNG per chain (distinguishable seeds)
    seed = 1e6 * (clock); seed = round(sum(seed));
    rng(seed + chainIdx, 'twister'); %#ok<PFTUS>
    
    localCount = zeros(H,W,'double');
    localSumI = zeros(H,W,'double');
    
    % initialize uniformly in domain
    z = (xmin + (xmax-xmin)*rand) + 1i*(ymin + (ymax-ymin)*rand);
    iCurrent = fractalFunc(z, params.maxIter);
    piCurrent = (iCurrent + eps) .^ params.beta;
    
    recorded = 0;
    reportEvery = nSteps/5e2;
    t0 = tic;
    for t = 1:stepsPerChain
        % propose
        zProp = z + params.sigma * (randn + 1i*randn);
        % boundary check
        if real(zProp) < xmin || real(zProp) > xmax || imag(zProp) < ymin || imag(zProp) > ymax
            accept = false;
        else
            iProp = fractalFunc(zProp, params.maxIter);
            piProp = (iProp + eps) .^ params.beta;
            alpha = min(1, piProp / (piCurrent + eps));
            accept = (rand < alpha);
        end
        
        if accept
            z = zProp; iCurrent = iProp; piCurrent = piProp;
        end
        
        if t > burnIn && mod(t-burnIn, thin) == 0
            [py, px] = mapToPixel(z);
            if r == 0
                localCount(py,px) = localCount(py,px) + 1;
                localSumI(py,px) = localSumI(py,px) + iCurrent;
            else
                yy = (py-r):(py+r); xx = (px-r):(px+r);
                yyidx = yy >=1 & yy <= H; xxidx = xx >=1 & xx <= W;
                kyUse = kern(yyidx, xxidx);
                YY = yy(yyidx); XX = xx(xxidx);
                % flatten and accumulate
                [YYg, XXg] = ndgrid(YY, XX);
                idx = sub2ind([H,W], YYg(:), XXg(:));
                localCount(idx) = localCount(idx) + kyUse(:);
                localSumI(idx) = localSumI(idx) + kyUse(:) * iCurrent;
            end
            recorded = recorded + 1;
        end
        if chainIdx == 1 && mod(t, reportEvery) == 0
            elapsed = toc(t0);
            pct = 100 * t / stepsPerChain;
            fprintf('[Chain %02d] Step %d / %d (%.1f%%) | recorded: %d | %.1fs elapsed\n', ...
                chainIdx, t, stepsPerChain, pct, recorded, elapsed);
            drawnow limitrate nocallbacks;
        end
    end
    
    countsCell{chainIdx} = localCount;
    sumIntCell{chainIdx} = localSumI;
end

% ----------------------- Combine worker results -------------------------
count = zeros(H,W,'double');
sumIntensity = zeros(H,W,'double');
for k = 1:numChains
    count = count + countsCell{k};
    sumIntensity = sumIntensity + sumIntCell{k};
end

mask = count > 0;
avgIntensity = zeros(H,W,'double');
avgIntensity(mask) = sumIntensity(mask) ./ count(mask);

% combine density and avgIntensity for visual appeal
density = count;
I = (log(1 + avgIntensity) .* (log(1 + density)));
I = I / max(I(:)+eps);

% ---------------------------- Save image -------------------------------
% convert to RGB using turbo colormap and save as PNG/TIFF
cmap = turbo(256);           % 256x3
idx = floor(I * (size(cmap,1)-1));  % 0..255
idx1 = idx + 1;              % 1..256
cmapRep = cmap(idx1(:), :);  % (H*W) x 3
rgb = reshape(cmapRep, [H, W, 3]);
% convert to uint8
rgb8 = uint8(round(255 * rgb));

% ensure the correct orientation (image coords -> display)
% The plotting used axis image tight xy; we saved with row=1 top, so flip vertically for conventional images:
rgb8 = flipud(rgb8);

% write file
outFile = params.outFile;
[~,~,ext] = fileparts(outFile);
if isempty(ext), outFile = [outFile '.png']; end
imwrite(rgb8, outFile);
fprintf('Saved render to %s\n', outFile);

% also show figure quickly
figure('Name','Metropolis Fractal (parallel)','Color','k','Position',[50 50 min(1300,1200) min(900,800)]);
imagesc([xmin xmax],[ymin ymax], I);
axis image tight xy
title(sprintf('Parallel Metropolis fractal: %s', outFile),'Color','w');
colormap turbo
set(gca,'XColor','w','YColor','w');

end

%% ----------------------- helper: mandelbrotIter ------------------------
function iter = mandelbrotIter(c, maxIter)
% scalar version of Mandelbrot escape time
z = 0;
iter = 0;
for k = 1:maxIter
    z = z*z + c;
    if (abs(z) > 2)
        iter = k;
        return
    end
end
iter = maxIter;
end
