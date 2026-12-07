"""Causal absolute-clock page masks; time is the number of committed real writes."""
FULL = (1 << 24) - 1
SHALLOW = (1 << 8) - 1
MIDDLE = SHALLOW << 8
DEEP = SHALLOW << 16
RULES = [f'{clock}_{group}_{phase}' for clock in ('steady', 'flip')
         for group in ('aligned','split','whole')
         for phase in range(3 if group=='whole' else 2)]

def groups(count, anchors, window):
    lower = max(anchors, count + 1 - window)
    start = lower + (lower-anchors)%2
    pairs = range(start,count-1,2)
    return lower, pairs

def visibility(count, anchors, window, rule):
    temporal, alloc, phase = rule.split('_')
    bit = int(phase)
    whole = alloc=='whole'
    if temporal=='flip': bit = (bit + count - anchors) % (3 if whole else 2)
    lower,pairs = groups(count, anchors, window)
    masks = {}
    for a in pairs:
        b=a+1
        if whole:
            # Whole-frame selection is well-defined once all six absolute writes are live.
            first = a-(a-anchors)%6
            if first>=lower and first+5<count:
                for t in (a,b):
                    if (t-first)%3==bit: masks[t]=0
            else:
                # A remaining pair has a 32-layer-page budget, not divisible by 24.
                # This deterministic fallback is independent of rotation, policy phase and time.
                hidden = a + ((a-anchors)//2)%2
                masks[hidden] = SHALLOW
        elif alloc=='aligned':
            masks[a if bit else b] = SHALLOW
        elif alloc=='split':
            m,d=(b,a) if bit else (a,b)
            masks[m]=SHALLOW|MIDDLE
            masks[d]=SHALLOW|DEEP
        else:
            raise ValueError(alloc)
    return masks
