My solution code for Bank Puzzle **BankPuzzle-bnrac3439cii-1**

# Notes

## 1. Extract Image Embeddings

I have used a hugging face transformer library to extract image embeddings. Doing so I will get image features as numerical matrices I can mathematically compare at further steps. I were exploring **Image feature extraction** section at huggingface.co to understand what model is better to use. When sorting the list with "top downloads" filter I have noticed that **facebook/dino-v2** model is the most popular. So I started from that choice.

I ended up with testing different models in terms of which one suits better from accuracy perspective:

- facebook/dinov2-small
- **facebook/dinov2-base** - this one is default choice for my docker build
- facebook/dinov2-large
- facebook/dinov3-vitl16-pretrain-lvd1689m

You can try different models with following docker build command:

```bash
docker build --build-arg MODEL=<some_model_from_models_folder> -t frame-order .
```

In general defining which is the best model to use depends on the use case where model accuracy versus resource consumption is the primary concern.

Here are some results that I got on my machine with **/examples/digits** dataset locally with `npm run dev examples/digits` command:

| Model                                    | Embeddings, ms | Distance Matrix, ms | TSP Solver, ms | Total, ms | Output        | Expected Output | Peak RSS, MiB |
| ---------------------------------------- | -------------: | ------------------: | -------------: | --------: | ------------- | --------------- | ------------: |
| facebook/dinov3-vitl16-pretrain-lvd1689m |       12396.57 |               71.87 |           0.49 |  12468.94 | 4, 5, 3, 2, 1 | 5, 4, 3, 2, 1   |       1480.02 |
| facebook/dinov2-large                    |       11503.56 |               82.91 |           0.46 |  11586.93 | 5, 3, 2, 4, 1 | 5, 4, 3, 2, 1   |       1487.24 |
| facebook/dinov2-base                     |        3376.03 |               62.72 |           0.40 |   3439.14 | 4, 5, 3, 2, 1 | 5, 4, 3, 2, 1   |        632.97 |
| facebook/dinov2-small                    |        1336.23 |               56.60 |           0.67 |   1393.49 | 5, 3, 2, 4, 1 | 5, 4, 3, 2, 1   |        355.17 |

As we can see _facebook/dinov2-base_ and _facebook/dinov3-vitl16-pretrain-lvd1689m_ produced the same results at the small dataset. But we need to bear in mind that the current dataset is too small to judge confidently that model accuracy is the same. Another interesting observation is relation time required to build embeddings versus everything else, where embeddings takes some 90% of total computational time. From my perspective it's related to heavy and complicated neural network architecture, basic laptop without GPU acceleration, system limitations such as the amount of asynchronous tasks the node.js environment is capable of doing in parallel with thread pools, reading images from the disk, initial model initialisation and preprocessing. And another interesting observation I have noticed lately when benchmarking real datasets that when number of frames increases the relative cost of computing the distance matrix becomes more significant (check the last section). This is consistent with its quadratic growth in the number of frames.

But another subtle benefit here is that we don't need any computational heavy server. Because of javascript language this solution is portable for browser environments, so we can download our code to the client's browser to perform computational heavy operations there with free WebGL GPU acceleration otherwise we can youse at the server only with costly Nvidia video cards.

Also as a small touch if you are interesting in testing application performance similarly to the table above (timings and memory usage), please build your Docker image with following optional build argument:

```bash
docker build --build-arg BENCHMARK=true --build-arg MODEL=<model_name_you_want_to_benchmark> -t frame-order .
```

You will see the output similar to this one in your console with performance metrics:

![Application performance debug](./assets/performance.png)

## 2. Compute Pairwise Distance Matrix

What we are going to do is to compare each image mathematically in terms of how similar each frame is to the other one. When comparing multidimensional vectors we can either determine actual distance between each of them or use **cosine similarity**. Second one is preferable as common practice for such tasks, it computes how different vectors are diverging in terms of angle instead of length.

At this step we just computing all possible pairwise distance combinations we might have between different frames known as **cosine distance** (1 - cosine similarity) and writing them down as **Pairwise distance matrix** which we will need at the next step.

P.S. If you are interesting, how many combinations your matrix might have, you can use this formula:

$$
x = \frac{n!}{k!(n - k)!}
$$

where k = 2 for our use case
and n - is number of frames you have

| Number of frames | Unique comparisons |
| ---------------: | -----------------: |
|                5 |                 10 |
|              100 |              4,950 |
|            1,000 |            499,500 |
|           10,000 |         49,995,000 |

## 3. Solve the task as Travelling salesperson algorithmic problem

What we are going to do at this step is just take an arbitrary frame and build a travelling path gradually from it to the closest one step by step until the final frame. Lastly we will compute which travelling distance is the shortest one and will use this sequence of frames as an answer for a task. It's done via steps below.

### Step 1. Apply Nearest neighbor algorithm

For the nearest neighbor algorithm we will build a linear path from an arbitrarily selected starting point to the last one and at each consecutive step we will jump to the closest neighbour that we haven't visited yet. That is also known as the Greedy algorithm example because it is quite simple from the surface but not necessarily will be the optimal solution from all possible ones. The problem with greedy algorithms is that they make decisions without knowing what will happen later. This is our starting point for further pathway improvement with the 2-Opt optimisation algorithm at the second step.

### Step 2. Apply 2-Opt optimisation algorithm

At this step we will try to improve our Nearest neighbor algorithm pathway assumption for the local optimal one. Currently we know that we have picked an arbitrary frame as the initial one and tried to reconstruct the sequence from that frame. That is far from what we are expecting. So instead of recomputing the path from scratch for all frames, we will try to improve the existing one with a 2-Opt optimisation algorithm.

That algorithm is something similar how human would approach sorting travelling path by himself:

![2-Opt boundaries](./assets/two-opt-boundaries.svg)

Here in this example we are swapping fragments B and C reversing the entire sequence between B and C, including both of them and checking if the new path is shorter than the previous one. We are repeating the process for all frames until after full pass we will not encounter any more improvements to apply. We need `EPSILON` as a floating-point tolerance to prevent the algorithm from treating insignificant numerical differences as actual improvements. Without that we are risking that algorithm might take a lot of unnecessary steps.

### Step 3. Compute optimum path distance

Lastly we need to calculate what is resulting in a complete traveling path for out traveling points after 2-Opt optimisation algorithm improvements. What we are going to do here is run a predefined amount of passages of Step 1 and Step 2 with different initial frames and different as a result optimised paths. We just need to pick the best one.

Important caveats here matter how many passages are we going to have to justify accuracy versus computational complexity. In our specific scenario I have picked following constrains:

- consider all individual frames as starting point
- do not exceed amount of passages more than total frames in any case
- in real world scenarios because of complexity of such computation we might find to be useful to control application behaviour with optional `TSP_MAX_STARTS=` environment variable that will limit total amount of _Step 3_ passages

## Running the Docker container

Please bear in mind that the command required to run the Docker container differs depending on your operating system and preferred terminal. All commands below should be executed from the project's root directory.

### macOS / Linux

```bash
docker run --rm --network none -v /examples/digits/:/frames:ro frame-order
```

### Windows — Git Bash

```bash
MSYS_NO_PATHCONV=1 docker run --rm --network none -v "$(pwd)/examples/digits:/frames:ro" frame-order
```

### Windows — PowerShell

```powershell
docker run --rm --network none -v "${PWD}/examples/digits:/frames:ro" frame-order
```

### Windows — Command Prompt (CMD)

```cmd
docker run --rm --network none -v "%CD%/examples/digits:/frames:ro" frame-order
```

## Limitations

With current implementation there is no way to determine the starting and ending frame. This effectively means reconstructed video frames might go in reverse order or in the correct one. Application might reconstruct a successful sequence of frames based on their mathematical similarity but this is an acknowledged constraint that it will not distinguish start and end frames.

Also mathematically the shortest path is not always the correct one as we can see from testing benchmarks above. By extracting image embeddings it's hard to understand what exactly they are representing and what exactly we are evaluating from them. For example we can take the model that effectively recognises numbers and it will do its best for example dataset but it will be bad for general purpose inferences. So having a general purposes model is also one of the accuracy tradeoffs we might encounter.

## Testing on real datasets

Additionally to basic `examples/digits` dataset I have introduced `examples/garden` and `examples/walk` datasets with shuffled names but deterministic output. I'm proud to share benchmarks from real video:

| Model                                    | Dataset | Embeddings, ms | Distance Matrix, ms | TSP Solver, ms | Total, ms | Output | Expected Output | Peak RSS, MiB |
| ---------------------------------------- | ------- | -------------: | ------------------: | -------------: | --------: | ------ | --------------- | ------------: |
| facebook/dinov2-small                    | garden  |        11004.7 |             2493.78 |           6.66 |  13505.15 | 44 - 1 | 1 - 44          |        675.90 |
| facebook/dinov2-base                     | garden  |       23917.47 |             4171.62 |           9.68 |  28098.77 | 44 - 1 | 1 - 44          |        913.83 |
| facebook/dinov2-large                    | garden  |       70185.29 |             5610.06 |           5.93 |  75801.28 | 44 - 1 | 1 - 44          |       1777.82 |
| facebook/dinov3-vitl16-pretrain-lvd1689m | garden  |       64770.87 |             5943.36 |           6.72 |  70720.95 | 44 - 1 | 1 - 44          |       1746.14 |
| facebook/dinov2-small                    | walk    |        7967.60 |             1557.59 |           3.78 |   9528.97 | 38 - 1 | 1 - 38          |        652.25 |
| facebook/dinov2-base                     | walk    |       20437.21 |             3135.46 |           5.78 |  23578.45 | 38 - 1 | 1 - 38          |        896.90 |
| facebook/dinov2-large                    | walk    |       61760.18 |             4179.33 |           9.40 |  65948.91 | 38 - 1 | 1 - 38          |       1734.17 |
| facebook/dinov3-vitl16-pretrain-lvd1689m | walk    |       46942.32 |             3348.57 |           5.49 |  50296.38 | 38 - 1 | 1 - 38          |       1791.14 |

## Dataset preparation

You can easily add your own datasets for testing purposes. For this scenario please split your video into independent video frames with some external tools from the internet and same somewhere within the project directory, for example at `examples` folder. The original frame filenames must be chronologically sortable before running your preparation script. Next you need to run following command from you terminal:

```bash
npm run prepare-dataset path/to/your/video/frames
```

Done. Alongside with the original folder you will get its shuffled version with filenames in the followiung format as an example `0dd4a985-8220-48e3-a792-6ea8dab7ce63_01.png`. You can still infer the original order by digits at the end of the file name after the "_" symbol. The numerical suffix is used exclusively for validating the results and is never used by the reconstruction algorithm.
