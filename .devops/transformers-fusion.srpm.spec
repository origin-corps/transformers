# SRPM for building from source and packaging an RPM for RPM-based distros.
# No invented maintainer. No secrets. Not claimed verified.
Name:           transformers-fusion
Version:        %( date "+%%Y%%m%%d" )
Release:        1%{?dist}
Summary:        C++20 quantization engine
License:        Apache-2.0
Source0:        https://github.com/origin-labs-ai/transformers/archive/refs/heads/main.tar.gz
BuildRequires:  coreutils cmake ninja-build gcc-c++ git
Requires:       libstdc++
URL:            https://github.com/origin-labs-ai/transformers

%define debug_package %{nil}
%define source_date_epoch_from_changelog 0

%description
Transformers-Fusion C++20 quantization engine. No model weights are included.

%prep
%setup -n transformers-main

%build
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=20 -DQUANT_BUILD_TESTS=ON -DQUANT_BUILD_BENCHMARKS=ON -DQUANT_BUILD_TOOLS=ON
cmake --build build --parallel

%check
ctest --test-dir build --output-on-failure --timeout 600

%install
mkdir -p %{buildroot}%{_bindir}
cp -p build/quant_infer %{buildroot}%{_bindir}/quant_infer
cp -p build/quant_convert %{buildroot}%{_bindir}/quant_convert
cp -p build/quant_bench %{buildroot}%{_bindir}/quant_bench
cp -p build/quant_server %{buildroot}%{_bindir}/quant_server
cp -p build/quant_serve %{buildroot}%{_bindir}/quant_serve
cp -p build/quant_quantize %{buildroot}%{_bindir}/quant_quantize

%clean
rm -rf %{buildroot}
rm -rf %{_builddir}/*

%files
%{_bindir}/quant_infer
%{_bindir}/quant_convert
%{_bindir}/quant_bench
%{_bindir}/quant_server
%{_bindir}/quant_serve
%{_bindir}/quant_quantize

%pre
%post
%preun
%postun

%changelog
