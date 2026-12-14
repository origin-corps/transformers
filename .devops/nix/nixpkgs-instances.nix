{ nixpkgs
, system ? builtins.currentSystem
, ...
}:

import nixpkgs { inherit system; }
