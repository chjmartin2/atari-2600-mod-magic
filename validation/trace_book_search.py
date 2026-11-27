"""Search waveform bytes and joined paths at a fixed Trace24 budget."""
import numpy as np

from modmagic import trace_codec as codec, trace_optimizer as opt


def fit_bytes(data, pool, skips, codes, transforms=None, *, extended=False):
    """Sweep all 256 byte values, including errors at both sides of joins."""
    addresses = codec.source_addresses(codes, skips, extended)
    mode = codes >> 20
    stride = codec.POOL_SIZE
    if transforms is None:
        gain = np.broadcast_to(mode[:, None], addresses.shape)
        samples, weights = data.target, data.weights
        gain_values = opt.GAIN_VALUES
    else:
        gain = np.repeat(np.asarray(transforms, np.int32)[mode]+16, codec.RUN, axis=1)
        backwards = np.isin(mode, codec.reverse_modes(extended))
        samples, weights = data.target.copy(), data.weights.copy()
        samples[backwards] = samples[backwards, ::-1]
        weights[backwards] = weights[backwards, ::-1]
        gain_values = (np.arange(-16,17)[:, None]*opt.SIGNED)>>4
    levels = len(gain_values)
    count = levels*stride
    index = (gain*stride+addresses).ravel()
    edges = np.arange(codec.RUN, codec.BLOCK, codec.RUN)
    a, b = addresses[:, edges-1], addresses[:, edges]
    w = opt.JOIN_WEIGHT*np.minimum(weights[:, edges-1], weights[:, edges])
    wanted = samples[:, edges]-samples[:, edges-1]
    first_gain, next_gain = gain[:, edges-1], gain[:, edges]
    interp = None
    if extended and np.any(mode == codec.HALF_MODE):
        half = (mode == codec.HALF_MODE)[:, None]
        odd = half & (np.arange(codec.BLOCK)%2 == 1) & (weights > 0)
        join = half & (w > 0)
        start = np.concatenate((addresses[odd], a[join]))
        direct = np.concatenate((addresses[odd], b[join]))
        points = np.stack((start, (start+1)&codec.POOL_MASK, direct), axis=1)
        # Odd points contribute an average. At a join subtract the direct
        # sample at the next run's head using its own signed gain.
        interp = (points, np.concatenate((gain[odd]-16, first_gain[join]-16)),
                  np.concatenate((np.zeros(np.count_nonzero(odd), np.int32), next_gain[join]-16)),
                  np.concatenate((weights[odd], w[join])), np.concatenate((samples[odd], -wanted[join])))
        weights[odd] = 0
        w[join] = 0
    weight = np.bincount(index, weights.ravel(), minlength=count)
    target = np.bincount(index, (weights*samples).ravel(), minlength=count)
    # A join may read the same byte with two different gains. Its pair of
    # coefficients must be evaluated together as a unary error term.
    same = (w > 0) & (a == b) & (first_gain != next_gain)
    extra = np.zeros((stride,256), np.float64)
    if same.any():
        diff = gain_values[next_gain[same]]-gain_values[first_gain[same]]
        cost = w[same,None]*(diff-wanted[same,None])**2
        np.add.at(extra,a[same],cost)
    live = (w > 0) & (a != b)
    a, b, w, wanted = (x[live] for x in (a, b, w, wanted))
    first_gain, next_gain = first_gain[live], next_gain[live]
    left, right = first_gain*stride+a, next_gain*stride+b
    weight += np.bincount(left, w, minlength=count)+np.bincount(right, w, minlength=count)
    square = weight.reshape(levels, stride).T @ (gain_values**2) + extra

    neighbors = [set() for _ in range(stride)]
    for x, y in zip(a.tolist(), b.tolist(), strict=True):
        neighbors[x].add(y)
        neighbors[y].add(x)
    if interp is not None:
        for x, y, z in interp[0].tolist():
            for q,r in ((x,y),(x,z),(y,z)):
                if q != r:
                    neighbors[q].add(r)
                    neighbors[r].add(q)
    colors = np.full(stride, -1, np.int32)
    for point in sorted(range(stride), key=lambda p: -len(neighbors[p])):
        taken = {colors[n] for n in neighbors[point]}
        colors[point] = next(k for k in range(len(taken)+1) if k not in taken)
    assert not np.any(colors[a] == colors[b])

    result = pool.astype(np.int32)+128
    for color in range(int(colors.max())+1):
        update = np.flatnonzero(colors == color)
        right_sample = gain_values[next_gain, result[b]]
        left_sample = gain_values[first_gain, result[a]]
        linear = target + np.bincount(left, w*(right_sample-wanted), minlength=count)
        linear += np.bincount(right, w*(left_sample+wanted), minlength=count)
        loss = square[update]-2*(linear.reshape(levels, stride).T[update] @ gain_values)
        if interp is not None:
            append_interp_loss(loss, update, result, colors, color, interp)
        best = loss.argmin(axis=1)
        rows = np.arange(len(update))
        improve = loss[rows, best] < loss[rows, result[update]]-1e-12
        result[update[improve]] = best[improve]
    return (result-128).astype(np.int16)


def append_interp_loss(loss, update, result, colors, color, terms):
    points, averaged_gain, direct_gain, weight, expected = terms
    selected = colors[points] == color
    active = selected.any(axis=1)
    selected, points = selected[active], points[active]
    destination = points[np.arange(len(points)), selected.argmax(axis=1)]
    values = result[points]-128
    a, b, c = (np.where(selected[:, k, None], opt.SIGNED, values[:, k, None]) for k in range(3))
    decoded = (((a+b)>>1)*averaged_gain[active, None])>>4
    direct = (c*direct_gain[active, None])>>4
    residual = decoded-direct-expected[active,None]
    np.add.at(loss, np.searchsorted(update, destination), weight[active,None]*residual**2)


def menu_proposals(costs, menu, width):
    """Rank all single-entry changes under the currently assigned paths."""
    options = []
    for slot in range(8):
        others = menu[:slot]+menu[slot+1:]
        remaining = costs[:, others].min(axis=1)
        losses = np.minimum(remaining[:, None], costs).sum(axis=0, dtype=np.float64)
        losses[list(menu)] = np.inf
        for value in np.argpartition(losses, 1)[:2]:
            options.append((float(losses[value]), slot, int(value)))
    return [menu[:slot]+(value,)+menu[slot+1:] for _, slot, value in sorted(options)[:width]]


def pool_proposals(data, pool, skips, codes, rng, width):
    """Replace difficult runs where the insertion is likely to disrupt few reads."""
    addresses = codec.addresses(codes, skips)
    wave, _ = opt.reconstruction(data, pool, skips, codes)
    residual = data.weights*(wave-data.target)**2
    priority = np.sum(residual.reshape(-1, 4, codec.RUN), axis=-1).ravel()
    hard = np.argsort(priority)[-min(192, len(priority)):]
    usage = np.bincount(addresses.ravel(), data.weights.ravel(), minlength=codec.POOL_SIZE)
    indices = (np.arange(codec.POOL_SIZE)[:, None]+np.arange(codec.RUN))&codec.POOL_MASK
    reads = usage[indices]
    skip_uses = [np.bincount((codes>>(11+3*j))&7, weights=np.sum(data.weights, axis=1), minlength=8)
                 for j in range(3)]
    for i, item in enumerate(rng.choice(hard, min(width, len(hard)), replace=False)):
        row, run = divmod(int(item), 4)
        part = slice(run*codec.RUN, (run+1)*codec.RUN)
        target = data.target[row, part]
        gain = min(4., 112/max(np.max(abs(target)), 1.))
        snippet = np.rint(gain*target).clip(-128,127).astype(np.int16)
        disruption = np.sum(reads*(pool[indices].astype(np.float32)-snippet)**2, axis=1)
        cheap = np.argpartition(disruption, 63)[:64]
        start = int(rng.choice(cheap))
        proposed = pool.copy()
        proposed[indices[start]] = snippet
        if run == 0 or i%4 == 0:
            yield 'waveform region', proposed, skips
            continue
        join = run-1
        offset = (start-int(addresses[row, join*codec.RUN])-codec.RUN)&codec.POOL_MASK
        menu = skips[join]
        if offset in menu:
            yield 'waveform region', proposed, skips
            continue
        slot = int(np.argsort(skip_uses[join])[i%3])
        updated = menu[:slot]+(offset,)+menu[slot+1:]
        yield 'waveform and skip', proposed, skips[:join]+(updated,)+skips[join+1:]


def search_book(gpu, data, pool, skips, rng, rounds, assess, checkpoint):
    """Keep a small beam of fully reassigned books and score it during fitting."""
    def evaluate(p, s):
        c = gpu.assign(data, p, s)
        return opt.reconstruction(data,p,s,c)[1], p, s, c

    beam = [evaluate(pool, skips)]
    promoted = beam[0]
    playback = assess(*promoted[1:])
    checkpoint(0, *promoted, playback, {'screened': 0, 'reassigned': 1}, True)
    for step in range(1, rounds+1):
        parent = beam[(step-1)%len(beam)]
        _, p, s, codes = parent
        active = np.flatnonzero(data.weights.any(axis=1))
        probe = np.sort(rng.choice(active, min(len(active), 768), replace=False))
        sample = opt.Training(data.target[probe], data.weights[probe])
        refit = fit_bytes(data,p,s,codes)
        fixed = opt.reconstruction(data,refit,s,codes)[1]
        assert fixed <= parent[0]+1e-7
        updated = evaluate(refit,s)
        if updated[0] < parent[0]:
            _, p, s, codes = updated
        recipes = list(pool_proposals(data,p,s,codes,rng,24))
        swap = []
        for join in range(3):
            cost = gpu.skip_costs(sample,p,s,codes[probe],join)
            choices = menu_proposals(cost, s[join], 6)
            swap.append(choices[0])
            recipes.extend(('skip',p,s[:join]+(menu,)+s[join+1:]) for menu in choices)
        recipes.append(('three skip menus',p,tuple(swap)))
        ranked = []
        for kind, candidate, menu in recipes:
            c = gpu.assign(sample, candidate, menu)
            ranked.append((opt.reconstruction(sample,candidate,menu,c)[1],kind,candidate,menu))
        ranked.sort(key=lambda row: row[0])
        finalists = ranked[:4]
        for kind in ('skip','waveform and skip','waveform region','three skip menus'):
            other = next((r for r in ranked if r[1] == kind), None)
            if other is not None and all(other is not row for row in finalists):
                finalists.append(other)
        judged = [(updated,'byte sweep')]
        for _, kind, candidate, menu in finalists:
            _, candidate, menu, c = evaluate(candidate, menu)
            refined = fit_bytes(data,candidate,menu,c)
            judged.append((evaluate(refined,menu),kind))
        for row, _ in judged:
            if any(row[2] == b[2] and np.array_equal(row[1],b[1]) for b in beam):
                continue
            beam.append(row)
        beam.sort(key=lambda row: row[0])
        del beam[3:]
        stats = {'screened':len(recipes),'reassigned':1+2*len(finalists),
                 'beam_waveform_losses':[b[0] for b in beam]}
        for row, kind in [*judged, (beam[0],'beam leader')]:
            score = assess(*row[1:])
            if score < playback and row[0] <= beam[0][0]*1.035:
                promoted, playback = row, score
                stats['promotion'] = kind
        print(f'Deep pass {step}/{rounds}: waveform {beam[0][0]:.5f}, promoted {promoted[0]:.5f}, '
              f'playback {playback:.1f}, screened {len(recipes)}', flush=True)
        checkpoint(step, *promoted, playback, stats, 'promotion' in stats)
    return promoted[1:], beam[0][1:]
