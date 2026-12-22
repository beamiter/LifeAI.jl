using Test, LifeAI

@testset "Chapter 165 strict multiple grounding boxes" begin
    one = "{\"bbox_2d\":[0,10,200,300],\"label\":\"red\"}"
    two = "{\"bbox_2d\":[500,600,1000,1000]}"
    payload = "[$one,$two]"
    boxes = [(0,10,200,300), (500,600,1000,1000)]
    @test parse_qwen3_vl_grounding_boxes(one) == boxes[1:1]
    @test parse_qwen3_vl_grounding_boxes("[$one]"; expected_count=1) == boxes[1:1]
    @test parse_qwen3_vl_grounding_boxes(payload; expected_count=2) == boxes
    @test parse_qwen3_vl_grounding_boxes("```json\n$payload\n```") == boxes
    @test parse_qwen3_vl_grounding_boxes("```\r\n$payload\r\n```") == boxes
    @test parse_qwen3_vl_grounding_box(one) == only(parse_qwen3_vl_grounding_boxes(one))
    @test_throws ArgumentError parse_qwen3_vl_grounding_box(payload)
    for bad in ("[]", "null", "1", "[1]", "[[1,2,3,4]]", "[$one,$one]",
        "[$one,{\"bbox_2d\":[0,10,200,300],\"label\":\"other\"}]",
        "{\"bbox_2d\":[1,2,3,4],\"bbox_2d\":[2,3,4,5]}",
        "{\"bbox_2d\":[1,2,3,4],\"label\":\"a\",\"label\":\"b\"}",
        "{\"bbox_2d\":[1,2,3,4],\"extra\":0}",
        "{\"bbox_2d\":[true,2,3,4]}", "{\"bbox_2d\":[1.0,2,3,4]}",
        "{\"bbox_2d\":[-1,2,3,4]}", "{\"bbox_2d\":[1,2,1001,4]}",
        "{\"bbox_2d\":[3,2,3,4]}", "{\"bbox_2d\":[1,4,3,2]}",
        "{\"bbox_2d\":[1,2,3]}", "{\"bbox_2d\":[1,2,3,4],\"label\":\" \"}",
        "{\"bbox_2d\":[1,2,3,4],\"label\":1}", "{\"label\":\"red\"}",
        "prefix $payload", "$payload suffix", "$payload $payload",
        "```python\n$payload\n```", "[$one,]", repeat(" ",32769)*one)
        @test_throws ArgumentError parse_qwen3_vl_grounding_boxes(bad)
    end
    for count in (0, -1, true, 1.0, 65, typemax(UInt128))
        @test_throws ArgumentError parse_qwen3_vl_grounding_boxes(payload; expected_count=count)
    end
    @test_throws ArgumentError parse_qwen3_vl_grounding_boxes(payload; expected_count=1)
    @test_throws ArgumentError parse_qwen3_vl_grounding_boxes(one; expected_count=2)
    many = ["{\"bbox_2d\":[$i,0,$(i+1),1]}" for i in 0:64]
    @test length(parse_qwen3_vl_grounding_boxes("["*join(many[1:64],",")*"]"; expected_count=64)) == 64
    @test_throws ArgumentError parse_qwen3_vl_grounding_boxes("["*join(many,",")*"]")
    @test_throws ArgumentError parse_qwen3_vl_grounding_box(repeat(" ",2049)*one)
end
