{
  description = "Pinned Gufo source-extension package for inclusionAI/Ling-3.2-air";
  inputs.gufo.url = "github:gufo-org/gufo/71440da35ea08e55035b7b85a68e9af915cde304";
  outputs = { self, gufo }: {
    packages.x86_64-linux.default = gufo.packages.x86_64-linux.default.override {
      extensions = [ self.outPath ];
    };
    lib.x86_64-linux.mkServe = args: gufo.lib.mkGufoServe (args // {
      system = "x86_64-linux";
      gufo = self.packages.x86_64-linux.default;
    });
  };
}
