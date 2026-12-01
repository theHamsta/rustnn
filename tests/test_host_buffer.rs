//! Public host buffer transfer API, including existing typed slice call forms.

#![cfg(any(feature = "burn-cpu-runtime", feature = "trtx-runtime"))]

use rustnn::error::Error;
use rustnn::mlcontext::{
    Backend, MLContext, MLContextOptions, MLPowerPreference, MLTensorDescriptor,
};
use rustnn::operator_enums::MLOperandDataType;

#[cfg(feature = "burn-cpu-runtime")]
fn context(backend: Backend) -> MLContext<'static> {
    MLContext::create(
        &MLContextOptions::new(MLPowerPreference::Default, false).with_rustnn_backend_hint(backend),
    )
    .unwrap()
}

fn round_trip(context: &mut MLContext<'_>) {
    let descriptor = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![4])
        .to_readable()
        .to_writable();
    let tensor = context.create_tensor(&descriptor).unwrap();
    let buffer = context
        .rustnn_create_host_buffer(tensor.rustnn_required_bytes())
        .unwrap();
    assert_eq!(buffer.len(), 16);
    assert!(!buffer.is_empty());
    assert_eq!(&*buffer.read().unwrap(), &[0u8; 16]);
    let input = [1.0f32, -2.0, 3.5, 0.0];
    buffer
        .write()
        .unwrap()
        .copy_from_slice(bytemuck::cast_slice(&input));
    context.write_tensor(&tensor, &buffer).unwrap();
    let mut output = [0.0f32; 4];
    context.read_tensor(&tensor, &mut output).unwrap();
    assert_eq!(output, input);

    // Exercise arrays, vectors, slices and mutable upload sources.
    context.write_tensor(&tensor, &input).unwrap();
    let mut vector = vec![0.0f32; 4];
    context.read_tensor(&tensor, &mut vector).unwrap();
    assert_eq!(vector, input);
    context.write_tensor(&tensor, &vector).unwrap();
    context.write_tensor(&tensor, &mut vector).unwrap();
    context.write_tensor(&tensor, vector.as_slice()).unwrap();
    context.read_tensor(&tensor, output.as_mut_slice()).unwrap();
    assert_eq!(output, input);

    // A clone is the same allocation; owned arguments are accepted too.
    let clone = buffer.clone();
    buffer.write().unwrap().fill(0);
    context.read_tensor(&tensor, clone).unwrap();
    assert_eq!(
        &*buffer.read().unwrap(),
        bytemuck::cast_slice::<f32, u8>(&input)
    );
    context.write_tensor(&tensor, buffer.clone()).unwrap();

    let short = context.rustnn_create_host_buffer(4).unwrap();
    assert!(matches!(
        context.read_tensor(&tensor, &short),
        Err(Error::WrongReadSize { .. })
    ));
    assert!(matches!(
        context.write_tensor(&tensor, &short),
        Err(Error::WrongWriteSize { .. })
    ));
    let mut unreadable_descriptor = descriptor.clone();
    unreadable_descriptor.set_readable(false);
    let unreadable = context.create_tensor(&unreadable_descriptor).unwrap();
    assert!(matches!(
        context.read_tensor(&unreadable, &buffer),
        Err(Error::ReadToNonReadableTensor { .. })
    ));
}

#[cfg(feature = "burn-cpu-runtime")]
#[test]
fn burn_host_buffer_and_slice_round_trip() {
    round_trip(&mut context(Backend::BurnCpu));
}

#[cfg(feature = "burn-cpu-runtime")]
#[test]
fn context_identity_and_buffer_lifetime() {
    let mut first = context(Backend::BurnCpu);
    let mut second = context(Backend::BurnCpu);
    let buffer = first.rustnn_create_host_buffer(4).unwrap();
    let tensor = second
        .create_tensor(
            &MLTensorDescriptor::new(MLOperandDataType::Uint8, vec![4])
                .to_readable()
                .to_writable(),
        )
        .unwrap();
    assert!(matches!(
        second.read_tensor(&tensor, &buffer),
        Err(Error::HostBufferContextMismatch)
    ));
    assert!(matches!(
        second.write_tensor(&tensor, &buffer),
        Err(Error::HostBufferContextMismatch)
    ));
    drop(first);
    buffer.write().unwrap().copy_from_slice(&[1, 2, 3, 4]);
    assert_eq!(&*buffer.read().unwrap(), &[1, 2, 3, 4]);
    assert!(second.rustnn_create_host_buffer(0).unwrap().is_empty());
}

#[cfg(feature = "trtx-runtime")]
fn trtx_context() -> Option<MLContext<'static>> {
    match MLContext::create(
        &MLContextOptions::new(MLPowerPreference::Default, true)
            .with_rustnn_backend_hint(Backend::Trtx),
    ) {
        Ok(context) => Some(context),
        Err(error @ Error::NoBackendAvailableForBackendHint { .. }) => {
            eprintln!("Skipping TensorRT host buffer test: {error}");
            None
        }
        Err(error) => panic!("TensorRT context creation failed: {error}"),
    }
}

#[cfg(feature = "trtx-runtime")]
#[test]
fn trtx_registered_host_buffer_round_trip_and_lifetime() {
    let Some(mut context) = trtx_context() else {
        return;
    };
    round_trip(&mut context);
    let buffer = context.rustnn_create_host_buffer(16).unwrap();
    {
        use cudarc::driver::sys;
        let bytes = buffer.read().unwrap();
        // SAFETY: The guard keeps this allocation alive. Registration changes
        // CUDA metadata, not its bytes. Registering it again must be rejected.
        let status =
            unsafe { sys::cuMemHostRegister_v2(bytes.as_ptr().cast_mut().cast(), bytes.len(), 0) };
        if status == sys::CUresult::CUDA_SUCCESS {
            // SAFETY: Undo the unexpected registration before failing the test.
            unsafe { sys::cuMemHostUnregister(bytes.as_ptr().cast_mut().cast()) };
            panic!("TensorRT host allocation was not registered at creation");
        }
        assert_eq!(
            status,
            sys::CUresult::CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED
        );
    }
    let empty = context.rustnn_create_host_buffer(0).unwrap();
    assert!(empty.is_empty());
    let tensor = context
        .create_tensor(
            &MLTensorDescriptor::new(MLOperandDataType::Uint8, vec![16])
                .to_readable()
                .to_writable(),
        )
        .unwrap();
    context.write_tensor(&tensor, &[9u8; 16]).unwrap();
    context.read_tensor(&tensor, &buffer).unwrap();
    // Registration retains the CUDA context even after its MLContext is gone.
    drop(context);
    std::thread::spawn(move || {
        assert_eq!(&*buffer.read().unwrap(), &[9; 16]);
        buffer.write().unwrap().fill(7);
        assert_eq!(&*buffer.read().unwrap(), &[7; 16]);
        drop(buffer);
    })
    .join()
    .unwrap();
}

#[cfg(feature = "trtx-runtime")]
#[test]
fn trtx_registered_buffers_pipeline_dispatches_and_reuse_input() {
    use rustnn::mlcontext::{MLGraphBuilder, MLNamedOperands, MLNamedTensors, MLOperandDescriptor};
    let Some(mut context) = trtx_context() else {
        return;
    };
    let mut builder = MLGraphBuilder::new(&mut context).unwrap();
    let descriptor = MLOperandDescriptor::new(MLOperandDataType::Float32, vec![4]);
    let input = builder.input("input", &descriptor).unwrap();
    let output = builder.relu(input).unwrap();
    let mut named = MLNamedOperands::new();
    named.insert("output", output);
    let mut graph = builder.build(&named).unwrap();
    let descriptor = MLTensorDescriptor::new(MLOperandDataType::Float32, vec![4]);
    let input_tensor = context.create_tensor(&descriptor.to_writable()).unwrap();
    let input_buffer = context.rustnn_create_host_buffer(16).unwrap();
    let mut downloads = Vec::new();
    for iteration in 0..16 {
        let values = [iteration as f32, -1.0, 0.5, -((iteration + 1) as f32)];
        input_buffer
            .write()
            .unwrap()
            .copy_from_slice(bytemuck::cast_slice(&values));
        context.write_tensor(&input_tensor, &input_buffer).unwrap();
        let output_tensor = context.create_tensor(&descriptor.to_readable()).unwrap();
        let mut inputs = MLNamedTensors::new();
        inputs.insert("input", &input_tensor);
        let mut outputs = MLNamedTensors::new();
        outputs.insert("output", &output_tensor);
        context.dispatch(&mut graph, &inputs, &outputs).unwrap();
        let output_buffer = context.rustnn_create_host_buffer(16).unwrap();
        context.read_tensor(&output_tensor, &output_buffer).unwrap();
        downloads.push((output_tensor, output_buffer, values.map(|v| v.max(0.0))));
    }
    for (_, buffer, expected) in downloads {
        let bytes = buffer.read().unwrap();
        for (actual, expected) in bytes.chunks_exact(4).zip(expected) {
            assert_eq!(f32::from_ne_bytes(actual.try_into().unwrap()), expected);
        }
    }
}
