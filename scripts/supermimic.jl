using LifeAI.SuperMimic
using LinearAlgebra
using Random

const USAGE = """
Usage:
  julia --project=. scripts/supermimic.jl train --task gencoord --xml G1.xml --checkpoint POLICY.jls [options] MOTION.npz ...
  julia --project=. scripts/supermimic.jl train --task maxcoord --xml G1.xml --checkpoint POLICY.jls [options] MOTION.npz ...
  julia --project=. scripts/supermimic.jl play --xml G1.xml --checkpoint POLICY.jls [options] MOTION.npz ...

Options:
  --task ID               gencoord, maxcoord or the official SuperMimic G1 task ID
  --library PATH          MuJoCo shared library (or set MUJOCO_LIBRARY)
  --python PATH           Python with NumPy for one-time asset loading
  --fps N                 Reference/control rate, default 50
  --decimation N          Physics steps per action, default 4
  --motion-joint-order    model, or a file of joint names in archive order
  --eval-steps N          Maximum steps in the first clip, default 250
  --seed N                Training seed, default 1
  --envs N                Independent simulated environments, default 1
  --iterations N          Training iterations, default 100
  --collect-steps N       Steps per environment per iteration, default 32
  --warmup-steps N        Random steps per environment, default 64
  --smoke                 Use small networks and short rollouts to check the pipeline
"""

function parse_options(args)
    options = Dict{String,String}()
    motions = String[]
    valid_options = ("--task", "--xml", "--checkpoint", "--library", "--python", "--fps",
        "--decimation", "--motion-joint-order", "--eval-steps", "--seed", "--envs",
        "--iterations", "--collect-steps", "--warmup-steps")
    i = 1
    while i <= length(args)
        token = args[i]
        if token == "--smoke"
            options[token] = "true"
        elseif token in valid_options
            i += 1
            i <= length(args) && !startswith(args[i], "--") ||
                throw(ArgumentError("$token requires a value"))
            options[token] = args[i]
        elseif startswith(token, "--")
            throw(ArgumentError("unknown option $token"))
        else
            push!(motions, token)
        end
        i += 1
    end
    return options, motions
end

function integer_option(options, key, default; minimum=1)
    n = parse(Int, get(options, key, string(default)))
    n >= minimum || throw(ArgumentError("$key must be at least $minimum"))
    return n
end

function train_policy(environments, motions, options, output)
    name = Symbol(get(options, "--task", "gencoord"))
    task = representation_task(name, first(environments).task)
    smoke = haskey(options, "--smoke")
    config = smoke ? TrainingConfig(wm_hidden=(24,), actor_hidden=(24,), critic_hidden=(16,),
        latent_dim=8, goal_frames=3, goal_stride=2, wm_steps=2, horizon=3,
        wm_batch=8, actor_batch=4, wm_updates=1, critic_epochs=1, critic_minibatches=1,
        replay_capacity=2_048) : TrainingConfig()
    trainer = Trainer(task, motions; config, rng=MersenneTwister(integer_option(options, "--seed", 1; minimum=0)))
    collector = Collector(environments, trainer)
    warmup = integer_option(options, "--warmup-steps", smoke ? 24 : 64; minimum=0)
    warmup > 0 && println("warmup ", collect!(trainer, collector, warmup; random_actions=true))
    updates = 0
    rounds = integer_option(options, "--iterations", smoke ? 2 : 100)
    steps = integer_option(options, "--collect-steps", smoke ? 8 : 32)
    for iteration in 1:rounds
        metrics = train_iteration!(trainer, collector; collect_steps=steps)
        updates += metrics.update !== nothing
        println("iteration=", iteration, " ", metrics)
        flush(stdout)
    end
    updates > 0 || error("no complete world model window was collected; increase warmup or collection length")
    mkpath(dirname(abspath(output)))
    println("checkpoint=", save_policy(output, trainer.policy), " updates=", updates)
    return load_policy(output)
end

function main(args)
    if isempty(args) || first(args) in ("-h", "--help")
        print(USAGE)
        return nothing
    end
    command = first(args)
    command in ("train", "play") || throw(ArgumentError("use train or play"))
    options, paths = parse_options(args[2:end])
    for key in ("--xml", "--checkpoint")
        haskey(options, key) || throw(ArgumentError("$key is required"))
    end
    isempty(paths) && throw(ArgumentError("supply at least one reference motion NPZ"))
    # These small MLPs and batches generally run faster with one BLAS thread.
    BLAS.set_num_threads(1)
    xml = options["--xml"]
    checkpoint = options["--checkpoint"]
    python = get(options, "--python", get(ENV, "PYTHON", "python3"))
    library = get(options, "--library", get(ENV, "MUJOCO_LIBRARY", "libmujoco"))
    dt = inv(Float32(integer_option(options, "--fps", 50)))
    decimation = integer_option(options, "--decimation", 4)
    skeleton = load_skeleton(xml; python, tracked_body_names=G1_TRACKED_BODIES)
    environments = MuJoCoEnv[]
    try
        count = command == "train" ? integer_option(options, "--envs", 1) : 1
        for _ in 1:count
            push!(environments, MuJoCoEnv(xml; library, dt, decimation, skeleton))
        end
        env = first(environments)
        order = get(options, "--motion-joint-order", nothing)
        joint_order = if order === nothing
            nothing
        elseif order == "model"
            env.joint_names
        else
            filter(!isempty, strip.(readlines(order)))
        end
        motions = MotionLibrary([load_motion(path, env; python, joint_order) for path in paths])
        policy = command == "train" ? train_policy(environments, motions, options, checkpoint) :
            load_policy(checkpoint)
        evaluation = evaluate_policy!(env, policy, motions;
            steps=integer_option(options, "--eval-steps", 250))
        println("task=", policy.representation, " evaluation=", evaluation)
    finally
        foreach(close, environments)
    end
    return nothing
end

main(ARGS)
