const std = @import("std");

pub fn build(b: *std.Build) !void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const build_options = b.addOptions();
    build_options.step.name = "safetensors-zg build options";
    const build_options_module = build_options.createModule();

    // Whether to enable official-style tensor ordering on serialize
    // (dtype discriminant descending, then name ascending).
    build_options.addOption(
        bool,
        "enable_sort",
        b.option(bool, "enable_sort", "Whether to enable official-style tensor ordering (dtype descending, then name) on serialize") orelse true,
    );

    const safetensors_zg = b.addModule("safetensors_zg", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "build_options", .module = build_options_module },
        },
    });

    const lib = b.addLibrary(.{
        .name = "safetensors_zg",
        .root_module = safetensors_zg,
        .linkage = .static,
    });

    b.installArtifact(lib);

    const benchmark = b.createModule(.{
        .root_source_file = b.path("src/benchmark.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "build_options", .module = build_options_module },
        },
    });

    const exe = b.addExecutable(.{
        .name = "benchmark_stz",
        .root_module = benchmark,
    });

    b.installArtifact(exe);
    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());

    run_cmd.addPassthruArgs();

    const run_step = b.step("run", "Run the app");
    run_step.dependOn(&run_cmd.step);

    const lib_unit_tests = b.addTest(.{
        .root_module = safetensors_zg,
    });

    const run_lib_unit_tests = b.addRunArtifact(lib_unit_tests);

    const exe_unit_tests = b.addTest(.{
        .root_module = benchmark,
    });

    const run_exe_unit_tests = b.addRunArtifact(exe_unit_tests);

    const test_step = b.step("test", "Run unit tests");
    test_step.dependOn(&run_lib_unit_tests.step);
    test_step.dependOn(&run_exe_unit_tests.step);
}
