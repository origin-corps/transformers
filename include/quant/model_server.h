#pragma once

// Public entry point of the Fusion model server (see src/model_server/).
//
// fusion_server_main parses command-line arguments, selects router or
// single-model mode, and serves until terminated. It is what the
// fusion-model-server executable runs; embedding callers that already hold
// parsed parameters use the internal overload declared in the server
// translation unit (it consumes the fusion_common params surface owned by
// the common layer).

int fusion_server_main(int argc, char ** argv);

// Requests a graceful shutdown of a fusion_server_main running on another
// thread (equivalent to raising termination through the signal path).
void fusion_server_terminate();
