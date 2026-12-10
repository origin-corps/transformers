{ pkgs }:

{
  default = pkgs.mkShell {
    packages = with pkgs; [
      cmake
      ninja
      pkg-config
      git
      clang
      clang-tools
      gcc
      gdb
      python3
    ];
    shellHook = ''
      echo "Transformers-Fusion dev shell"
      echo "Configure: cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=20"
      echo "Test: ctest --test-dir build --output-on-failure"
    '';
  };
}
