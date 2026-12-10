{ lib
, stdenv
, cmake
, ninja
, pkg-config
, git
, transformersVersion ? "0.0.0"
}:

stdenv.mkDerivation {
  pname = "transformers-fusion";
  version = transformersVersion;

  src = lib.cleanSource ../..;

  nativeBuildInputs = [ cmake ninja pkg-config git ];

  cmakeFlags = [
    "-DCMAKE_CXX_STANDARD=20"
    "-DQUANT_BUILD_TESTS=ON"
    "-DQUANT_BUILD_BENCHMARKS=ON"
    "-DQUANT_BUILD_TOOLS=ON"
    "-DQUANT_CUDA=OFF"
    "-DQUANT_VULKAN=OFF"
  ];

  # Not verified with `nix build`. No-skip test requirement is not relaxed.
  checkPhase = ''
    ctest --test-dir build --output-on-failure --timeout 600
  '';
  doCheck = true;

  meta = with lib; {
    description = "Transformers-Fusion C++20 quantization engine";
    homepage = "https://github.com/origin-labs-ai/transformers";
    license = licenses.asl20;
    platforms = platforms.all;
    mainProgram = "quant_infer";
  };
}
