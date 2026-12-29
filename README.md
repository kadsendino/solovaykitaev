# solovaykitaev

This is an Implementation of the Solovay-Kitaev Algorithm in Rust for Logosq.

## Installation

To import the library into any existing Rust project use

```
cargo add solovaykitaev
```

Alternatively, it can be imported by adding the library as a dependency in the `Cargo.toml` file as follows:

```
[dependencis]
solovaykitaev = 0.2.0
```

## Example

```
use solovaykitaev::SolovayKitaev;
use solovaykitaev::instruction_set::InstructionSet;
use solovaykitaev::labeled_gate::{LabeledGate, h_lgate, t_lgate, z_lgate};
use solovaykitaev::sk_result::SKResult;

fn main() {
    let instructions_set : InstructionSet = InstructionSet::new(vec![h_lgate(),t_lgate()]);
    let gate_to_approximate : LabeledGate = z_lgate();

    let mut sk = SolovayKitaev::new(instructions_set,4);
    let result : SKResult = sk.sk(gate_to_approximate.clone(), 1);
    println!("{:?}",result.labels());
    println!("error={}", result.error());
}
```

## Thesis

This library was developed in the circumstances of my bachelor thesis.
