{ pkgs }:

rec {
  transformers-fusion = pkgs.callPackage ./package.nix { };
  default = transformers-fusion;
  fusion-server = transformers-fusion;
  transformers = transformers-fusion;
}
