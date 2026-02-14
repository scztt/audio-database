Lets switch how we handle time....

what we have:
    - sections (these are interpolations between two files)
        - fixed length (in seconds), chosen randomly from a range until we fill our time
    - subdivisions (subdivisions of sections, with different settings)
    - a global "tide" setting...
    - for settings that have `deep` and `fast` values
        - we choose a value for BOTH, 
        - and then use the `tide` to randomly choose one or the other
        - so if `deep: 10` and `fast: 1` and `tide: 0.25`, we have a 75% chance of choosing the deep value and a 25% chance of choosing the fast value
    - all randomized values have `min`, `max`, and `mid`
        - min and max are obvious, mid is the median (biases toward one end of the range or the other)
        - so min: 0, max: 10, mid: 2 means half of values are below 2 and half are above (distribution is skewed down)
          
what we do:
- Set an `overall_time` (seconds)...
- Set a global `tide` setting:
    - `deep_weight`: an arbitrary weight value, floating point
    - `fast_weight`: an arbitrary weight value, floating point
    - `speed`: how long for a full cycle
        - speed controls a -1..1 sine oscillator with a random start phase, with a periodicity of `speed` seconds
            - tide = sine(time * 2pi / speed + start_phase) (I think....)
        - the ACTUAL weights for choosing deep vs fast are determined by:
            - weighted_choice(deep_weight * pow(2, tide), fast_weight * pow(2, 1-tide))) -> {`deep` or `fast`}
            - meaning: when tide = 0, we have original weights, when tide = -1 we double change of `fast` but half `deep`, and vice versa
            - probably we have to normalize the weights so they sum to 1?
- Set a `section_length`: {min, max, mid} (in seconds)
    - this is not affected by tide
    - we choose random section lengths until we fill out time (if we're over, we trim the first and last so it all fits)
- we populate a section with `subdivisions` according to:    
    - global `subdivision_length`
        - `deep`: {min, max, mid} (in seconds)
        - `fast`: {min, max, mid} (in seconds)
        - for each subdivision, we pick a subdivision_length by randomly choosing deep vs fast according to tide, and then rolling the deep or fast distribution and getting the value
    - global `grain_step` (in seconds, how often we trigger a grain)
        - `deep`: min, max, and mid (in seconds)
        - `fast`: min, max, and mid (in seconds)
        - roll twice for a subdivision, based on start/end tide values - this becomes start and end grain_step
    - global `grain_overlap` (how many grains overlap at once... grain length is grain_step * grain_overlap, so 2 means 2 grains at once, 1.1  means slight crossfade)
        - `deep`: min, max, and mid (in seconds)
        - `fast`: min, max, and mid (in seconds)
        - roll twice for a subdivision, based on start/end tide values - this becomes start and end grain_step
    - global `blend_fft_size` size
        - `deep`: e.g. [2048, 4092, 8192]
        - `fast`: e.g. [256, 512, 1024]
        - for each subdivision, we pick an fft size by randomly choosing deep vs fast according to tide (constant for subdivision)
    - global `blend_taper`
        - `deep`: min, max, and mid (in seconds)
        - `fast`: min, max, and mid (in seconds)
        - roll twice for a subdivision, based on start/end tide values - this becomes start and end blend_taper. This is used for each transition.
- we keep creating subdivisions with these settings until we fill `section_length`. we trim the last subdivision to fit the section length

I THINK the above should be what ends up in the "score" we render from the config...

We *RENDER* our piece by rendering each *section* as an interpolation, and then blending at edges of the section according to our curren grain_overlap.
- first we construct a list of ALL GRAINS for the section, by:
    - stepping through subdivisions
    - ramping our grain start times according to each subdivisions start and ending grain_step (linearly interpolating between the two)
    - for each grain, we choose a duration based on the grain_overlap (grain_duration = grain_step * grain_overlap), also linearly interpolating
- The total grain count tells us how many interpolation points we need.
    - we run the interpolation based on the global settings for interpolation (e.g. target pool size etc)
- Now we have a list of grains with their settings, and a list of sound files + time points for each of them...
    - we render according to these settings. I believe nothing should be random at this point!
    - we render into one of two separate audio buffers randomly, and then just mix the buffers together (as we are doing now)

IMPORTANT: The "config" vs "score" distinction: in the score, we have chosen our sections, their files, and their overall settings. We have NOT subdivided them, nor have we chosen subdivision settings. These will be deterministic because we have a per-section seed, that determines all random number generation within.


Am i missing anything? **Everything else should be as it is now**, this really just clarifies our TIME handling, and changes tide a bit - and reworks some settings to be clearer....

And, one more thing: we ABSOLUTELY need to make sure when we PLAY FILES BACK, we are reading them and playing them back in stereo (even though our db is in mono). Probably we are, but just making sure.
