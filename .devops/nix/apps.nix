{ pkgs }:

let
  package = pkgs.callPackage ./package.nix { };
in
{
  default = {
    type = "app";
    program = "${package}/bin/quant_infer";
  };
  fusion-server = {
    type = "app";
    program = "${package}/bin/quant_server";
  };
  transformers = {
    type = "app";
    program = "${package}/bin/quant_infer";
  };
}
