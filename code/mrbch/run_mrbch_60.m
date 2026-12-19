function result_table = run_mrbch_60(varargin)
%RUN_MRBCH_60 Run MRBCH 25 times on all 60 cases for the paper protocol.

script_dir = fileparts(mfilename('fullpath'));
repo_root = fileparts(fileparts(script_dir));

p = inputParser;
addParameter(p, 'ManifestCSV', ...
    fullfile(repo_root, 'data', 'benchmark60', 'manifest.csv'), ...
    @(x) ischar(x) || isstring(x));
addParameter(p, 'OutputCSV', ...
    fullfile(repo_root, 'results', 'mrbch_60.csv'), ...
    @(x) ischar(x) || isstring(x));
addParameter(p, 'MaxCases', 60, ...
    @(x) isnumeric(x) && isscalar(x) && x >= 1);
addParameter(p, 'Repeats', 25, ...
    @(x) isnumeric(x) && isscalar(x) && x >= 1);
parse(p, varargin{:});
opt = p.Results;

manifest_file = char(string(opt.ManifestCSV));
output_file = char(string(opt.OutputCSV));
manifest = readtable(manifest_file, 'Delimiter', ',', 'TextType', 'string', ...
    'VariableNamingRule', 'preserve');
assert(height(manifest) == 60, 'Expected exactly 60 benchmark cases.');
assert(isequal(double(manifest.('global_index')), (1:60)'), ...
    'Benchmark manifest order is invalid.');

case_count = min(60, round(double(opt.MaxCases)));
repeat_count = round(double(opt.Repeats));
rows = repmat(struct( ...
    'Repeat', 0, 'GlobalIndex', 0, 'BenchmarkID', "", 'Group', "", ...
    'Fitness', 0, 'TimeSec', 0, 'SelectedCount', 0), ...
    case_count * repeat_count, 1);
output_index = 0;

for row_index = 1:case_count
    raw_path = char(manifest.('raw_mat')(row_index));
    if exist(raw_path, 'file') ~= 2
        raw_path = fullfile(fileparts(manifest_file), raw_path);
    end
    source = load(raw_path, 'inst');
    assert(isfield(source, 'inst'), 'Missing inst in %s.', raw_path);
    inst = normalize_instance_local(source.inst);

    for repeat_index = 1:repeat_count
        started = tic;
        [fitness, stats] = ECHSATT_dynamic_continuous( ...
            inst.radar_num, inst.radar_tbegin_cell, inst.radar_tend_cell, ...
            inst.radar_pr_cell, inst.weapon_pr_matrix, inst.danyao_constraint, ...
            inst.strike_constraint, inst.radar_constraint, inst.weapon_vp_matrix, ...
            inst.col, inst.V_matrix, inst.radar_window, ...
            inst.target_channel_demand, inst.weapon_launch_min_gap);
        elapsed = toc(started);
        assert(stats.min_remaining_capacity >= -1e-9, ...
            'MRBCH channel infeasibility in case %d, repeat %d.', ...
            row_index, repeat_index);

        output_index = output_index + 1;
        rows(output_index) = struct( ...
            'Repeat', repeat_index, ...
            'GlobalIndex', double(manifest.('global_index')(row_index)), ...
            'BenchmarkID', string(manifest.('benchmark_id')(row_index)), ...
            'Group', string(manifest.('group')(row_index)), ...
            'Fitness', double(fitness), ...
            'TimeSec', double(elapsed), ...
            'SelectedCount', double(stats.accepted));
        fprintf('MRBCH case=%02d/60 repeat=%02d/%02d fit=%.12g sec=%.4f\n', ...
            row_index, repeat_index, repeat_count, fitness, elapsed);
    end
end

result_table = struct2table(rows);
output_dir = fileparts(output_file);
if exist(output_dir, 'dir') ~= 7, mkdir(output_dir); end
writetable(result_table, output_file);
fprintf('MRBCH_COMPLETE rows=%d repeats_per_case=%d csv=%s\n', ...
    height(result_table), repeat_count, output_file);
end


function inst = normalize_instance_local(inst)
if ~isfield(inst, 'target_channel_demand') || isempty(inst.target_channel_demand)
    inst.target_channel_demand = ones(1, double(inst.col));
end
inst.target_channel_demand = round(double(inst.target_channel_demand(:)'));

if ~isfield(inst, 'weapon_launch_min_gap') || isempty(inst.weapon_launch_min_gap)
    if isfield(inst, 'W_Turn') && ~isempty(inst.W_Turn)
        inst.weapon_launch_min_gap = double(inst.W_Turn(:)');
    else
        inst.weapon_launch_min_gap = zeros(1, size(inst.weapon_pr_matrix, 1));
    end
end
inst.weapon_launch_min_gap = round(double(inst.weapon_launch_min_gap(:)'));
assert(numel(inst.weapon_launch_min_gap) == size(inst.weapon_pr_matrix, 1));
assert(numel(inst.target_channel_demand) == double(inst.col));
end
