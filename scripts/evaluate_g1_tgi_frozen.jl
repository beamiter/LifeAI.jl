#!/usr/bin/env julia
# Re-evaluate an existing, trusted Julia checkpoint on held-out episodes.
include("evaluate_g1_tgi_contacts.jl")

function evaluate_g1_frozen(xml,trace,checkpoint,expected_digest,output)
    ispath(output) && error("choose a new evaluation directory")
    # Use the bytes just hashed. Serialization files must come from a trusted
    # run of fit_g1_tgi_motion.jl. A checksum guards against accidental mixups.
    payload = read(checkpoint)
    bytes2hex(sha256(payload)) == expected_digest || error("unexpected motion checkpoint")
    saved = deserialize(IOBuffer(payload))
    function restore(kin,terrain,train)
        saved.joint_mask == kin.joint_mask || error("wrong joint mask")
        expected = Set(f.validation_seed for f in saved.method.folds)
        Set(first(ep).seed for ep in train) == expected || error("training seeds differ")
        sum(length,train) == saved.method.clean_samples || error("training sample count differs")
        model,_ = setup_impulse_world_model(Xoshiro(saved.seed),kin.joint_mask;
            hidden=(saved.width,),normalization=saved.normalization)
        return merge(saved,(;model))
    end
    mkpath(output)
    baseline = joinpath(output,"original")
    frozen = joinpath(output,"corrected")
    mkdir(baseline)
    mkdir(frozen)
    evaluate_g1_contacts(xml,trace,joinpath(baseline,"contacts.json"),joinpath(baseline,"forecasts.jsonl"))
    evaluate_g1_contacts(xml,trace,joinpath(frozen,"contacts.json"),joinpath(frozen,"forecasts.jsonl");trainer=restore)
    write(joinpath(output,"checkpoint.sha256"),expected_digest*"\n")
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS)==5 || error("Usage: evaluate_g1_tgi_frozen.jl G1.xml TRACE.jsonl TRUSTED_MODEL.jls SHA256 OUTPUT_DIR")
    evaluate_g1_frozen(ARGS...)
end
