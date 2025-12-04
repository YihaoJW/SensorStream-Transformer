def wipe_channel_wise_dim(config,
                          wipe_input_layer: bool = False,
                          wipe_output_layer: bool = False,
                          lstm: bool = False,
                          scale_on_modalities: bool = False):
    if wipe_input_layer:
        for input_layer in config["x_embeds"]:
            input_layer["channel_wised_embed_dim"] = 0
    if wipe_output_layer and "output_layers" in config:
        for output_layer in config["output_layers"]:
            output_layer["channel_wised_dim"] = 0
    if lstm is True:
        config["decoder_config"]["time_sequence_method"] = "lstm"
    if scale_on_modalities:
        mod_count = len(config["x_embeds"])
        config["decoder_config"]["attn_embed_dim"] = config["decoder_config"]["attn_embed_dim"] * mod_count
        config["decoder_config"]["embed_dim"] = config["decoder_config"]["embed_dim"] * mod_count
    return config
