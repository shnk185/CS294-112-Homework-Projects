# Extras
* Some more thoughts / findings about project

## Files
* Gameplay\_videos: gameplay videos for vanilla and double dqn
* Raw\_ascii\_dumps\_of\_frames: Single observation provided by dqn wrappers, it is a maxpool of 2 frames.
* convert\_to\_ascii.py: python script used to convert numpy array dumps to ascii

### Gameplay
* One thing that can be observed from the way our agent plays is that it learns well how to get a point, and exploits it again and again, an example of this can be seen in double dqn last gameplay, points 2,3,4,5 all use same strategy: Opponent goes up to hit the ball and ball comes down to the right, out agent goes up a little and hits the ball hard with the bottom edge to do a `smash` and get an easy point.
* While the 3rd point got by the oppenent is embarrassing, human's won't lose a point so easily.
* Also the opponent does not seem particularly intelligent
* But these things depend a lot more on training conditions, and the provided defaults are used here.

### Hyperparameters
* The total timesteps are set too high (2e8), but to match the provided benchmarks, the parameters were not changed while training. Particularly noticeable is the exploration epsilon which went down to ~0.086 at end of training (~4e6), but is expected to go down to 0.01 at end of training according to the exploration schedule. So the agent is infact exploring at the end of training also.

### What do the observations look like?
* While coding up the solution, it was found that in atari\_wrappers.py, the observation consists of not one but 2 frames that are maxpooled together, maybe this is because this way it also encodes 'motion'. And allows us to use a smaller frame history size. 
* This can be seen by comparing file\_b\_0out and file\_b\_1out which correspond to the blue channel of the two frames, The ball moves a little in upper right direction between the two frames. (assuming images are encoded as rgb..)

#### More
* Some things are still listed as todos, a lot of things can be analyzed other than changing the hyperparameters, like the effect of 'noop' on training, having more / less frames in maxpool etc.
