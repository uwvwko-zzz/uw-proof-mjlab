"""Per-terrain course diagnostics; no changes to rewards or promotion rules."""
import torch


def log_terrain_progress(env, env_ids, previous_levels):
    terrain = env.scene.terrain
    generator = terrain.cfg.terrain_generator
    names = list(generator.sub_terrains)
    count, rows = len(names), generator.num_rows
    types, levels = terrain.terrain_types, terrain.terrain_levels
    dtype = torch.float32
    histogram = torch.bincount(types * rows + levels, minlength=count * rows).reshape(count, rows).to(dtype)
    population = histogram.sum(1)
    denominator = population.clamp_min(1)
    grid = torch.arange(rows, device=env.device)
    if not hasattr(env, '_terrain_diagnostics'):
        env._terrain_diagnostics = {
            'resets': torch.zeros(count, device=env.device),
            'increased': torch.zeros(count, device=env.device),
            'decreased': torch.zeros(count, device=env.device),
            'wall_completed': torch.zeros(3, device=env.device),
            'wall_crossed': torch.zeros(3, device=env.device),
        }
    state = env._terrain_diagnostics
    reset_types = types[env_ids]
    difference = levels[env_ids] - previous_levels
    state['resets'] += torch.bincount(reset_types, minlength=count)
    state['increased'] += torch.bincount(reset_types, weights=(difference > 0).to(dtype), minlength=count)
    state['decreased'] += torch.bincount(reset_types, weights=(difference < 0).to(dtype), minlength=count)
    log = env.extras['log']
    for index, name in enumerate(names):
        prefix = 'Terrain/' + name + '/'
        log[prefix+'env_count'] = population[index]
        log[prefix+'mean_level'] = (histogram[index]*grid).sum()/denominator[index]
        log[prefix+'max_level'] = torch.where(histogram[index]>0,grid,0).max()
        log[prefix+'reset_count_total'] = state['resets'][index]
        log[prefix+'level_increased_fraction_total'] = state['increased'][index]/state['resets'][index].clamp_min(1)
        log[prefix+'level_decreased_fraction_total'] = state['decreased'][index]/state['resets'][index].clamp_min(1)
        for level in range(rows):
            log[prefix+f'level_{level}_fraction'] = histogram[index,level]/denominator[index]
    if 'high_wall' in names and hasattr(env, '_wall_progress'):
        index = names.index('high_wall')
        selected = reset_types == index
        progress = env._wall_progress
        valid_cross = progress['passed'][env_ids].all(-1) & ~progress['invalid'][env_ids]
        state['wall_crossed'] += (valid_cross & selected[:,None]).sum(0)
        state['wall_completed'] += (progress['done'][env_ids] & selected[:,None]).sum(0)
        for j in range(3):
            prefix=f'Terrain/high_wall/wall_{j+1}_'
            log[prefix+'crossed_fraction_total'] = state['wall_crossed'][j]/state['resets'][index].clamp_min(1)
            log[prefix+'completed_fraction_total'] = state['wall_completed'][j]/state['resets'][index].clamp_min(1)
