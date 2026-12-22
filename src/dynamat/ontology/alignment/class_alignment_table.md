# Ontology alignment: classes and main properties

DynaMat terms against the PMD Core Ontology (PMDco), the Tensile Test Ontology (TTO), the Mechanical Testing Ontology (MTO) and BFO. The mappings are those of `class_alignment.ttl` in this folder, which also lists the sources; `tests/ontology/test_class_alignment.py` checks that the two agree. Releases checked 2026-12-22.

The relation is read from the DynaMat term: with `broadMatch` the target is broader, with `narrowMatch` it is narrower.

## Counts

| Target | Terms compared | Counterpart (close or narrow) | Broader term only | Related term only | No match | Without a counterpart |
|---|---|---|---|---|---|---|
| PMDco 3.1.2 | 48 | 20 | 22 | 1 | 5 | 28 |
| PMDco 2.0.8 | 49 | 14 | 26 | 0 | 9 | 35 |
| TTO 3.0.0 | 48 | 1 | 0 | 0 | 47 | 47 |
| MTO 4.0.2 | 48 | 13 | 11 | 1 | 23 | 35 |
| BFO 2020 | 4 | 2 | 2 | 0 | 0 | 2 |

BFO is compared for the top classes only. `dyn:Entity`, and outside PMDco 2.0.8 `dyn:PhysicalObject`, are compared with BFO only, because the other targets take these classes from BFO (PMDco 2.0.8: from PROV-O). The one TTO counterpart is in TTO 2.0.1.

Terms without a close or narrow match in any target: `dyn:DynamicTest`, `dyn:QuasistaticTest`, `dyn:SHPBCompression`, `dyn:SHPBAnalysisActivity`, `dyn:ShiftSearchActivity`, `dyn:CalibrationActivity`, `dyn:EnsembleAggregationActivity`, `dyn:SHPBSimulationActivity`, `dyn:Bar`, `dyn:StrainGauge`, `dyn:PulseShaper`, `dyn:PulseWindow`, `dyn:MaterialModel`, `dyn:JCParameterCard`, `dyn:ZAParameterCard`, `dyn:EnsembleAggregationCard`, `dyn:ScienceTrustCard`, `dyn:performedOn`, `dyn:hasMaterial`, `dyn:hasDataSeries`, `dyn:derivedFrom`, `dyn:hasAnalysis`.

## Mapped terms

| DynaMat term | Target ontology and release | Target IRI | Target label | SKOS relation | Note |
|---|---|---|---|---|---|
| `dyn:Entity` | BFO 2020 | <http://purl.obolibrary.org/obo/BFO_0000001> | entity | `skos:closeMatch` | dyn:Entity covers things and activities alike, as BFO's entity does; it is not prov:Entity. |
| `dyn:PhysicalObject` | PMDco 2.0.8 | <https://w3id.org/pmd/co/Object> | Object | `skos:closeMatch` | The PMDco class also admits simulated objects. |
| `dyn:PhysicalObject` | BFO 2020 | <http://purl.obolibrary.org/obo/BFO_0000040> | material entity | `skos:closeMatch` | Material entity rather than BFO object: dyn:Material is a physical object too, and a portion of matter is no BFO object. |
| `dyn:InformationObject` | PMDco 3.1.2 | <http://purl.obolibrary.org/obo/IAO_0000030> | information content entity | `skos:closeMatch` |  |
| `dyn:InformationObject` | PMDco 2.0.8 | <https://w3id.org/pmd/co/DigitalEntity> | Digital Entity | `skos:closeMatch` |  |
| `dyn:InformationObject` | MTO 4.0.2 | <https://spec.industrialontologies.org/ontology/core/Core/InformationContentEntity> | InformationContentEntity | `skos:closeMatch` |  |
| `dyn:InformationObject` | BFO 2020 | <http://purl.obolibrary.org/obo/BFO_0000031> | generically dependent continuant | `skos:broadMatch` | The BFO parent of IAO's information content entity. |
| `dyn:Activity` | PMDco 3.1.2 | <http://purl.obolibrary.org/obo/COB_0000082> | planned process | `skos:closeMatch` | PMDco 2.x put this on prov:Activity; 3.x moved it under the BFO process. |
| `dyn:Activity` | PMDco 2.0.8 | <https://w3id.org/pmd/co/Process> | Process | `skos:closeMatch` | Both are subclasses of prov:Activity. |
| `dyn:Activity` | MTO 4.0.2 | <https://spec.industrialontologies.org/ontology/core/Core/PlannedProcess> | PlannedProcess | `skos:closeMatch` |  |
| `dyn:Activity` | BFO 2020 | <http://purl.obolibrary.org/obo/BFO_0000015> | process | `skos:broadMatch` | A dyn:Activity is always carried out by someone for a purpose; a BFO process need not be. |
| `dyn:LaboratoryActivity` | PMDco 3.1.2 | <http://purl.obolibrary.org/obo/OBI_0000070> | assay | `skos:closeMatch` | Both examine a physical object to produce information about it. |
| `dyn:LaboratoryActivity` | PMDco 2.0.8 | <https://w3id.org/pmd/co/AnalysingProcess> | Analysing Process | `skos:closeMatch` | 'Analysing' here means gaining new measurements, not reducing data. Measuring Process is its subclass. |
| `dyn:LaboratoryActivity` | MTO 4.0.2 | <https://purl.matolab.org/mseo/mid/Experiment> | Experiment | `skos:closeMatch` | A subclass of the IOF measurement process: the measuring side of MTO's split. |
| `dyn:ComputationalActivity` | PMDco 3.1.2 | <https://w3id.org/pmd/co/PMD_0000583> | computing process | `skos:closeMatch` |  |
| `dyn:ComputationalActivity` | PMDco 2.0.8 | <https://w3id.org/pmd/co/SimulationProcess> | Simulation Process | `skos:narrowMatch` | The only computational process of 2.0.8. |
| `dyn:ComputationalActivity` | MTO 4.0.2 | <https://purl.matolab.org/mseo/mid/ActOfAnalysing> | ActOfAnalysing | `skos:relatedMatch` | The analysing side of MTO's split; not limited to computation, and without simulation. |
| `dyn:MechanicalTest` | PMDco 3.1.2 | <https://w3id.org/pmd/co/PMD_0000849> | mechanical property analyzing process | `skos:closeMatch` |  |
| `dyn:MechanicalTest` | PMDco 2.0.8 | <https://w3id.org/pmd/co/MechanicalTestingProcess> | Mechanical Testing Process | `skos:closeMatch` |  |
| `dyn:MechanicalTest` | MTO 4.0.2 | <https://gitlab.com/kupferdigital/ontologies/mechanical-testing-ontology/MechanicalTesting> | MechanicalTesting | `skos:closeMatch` |  |
| `dyn:DynamicTest` | PMDco 3.1.2 | <https://w3id.org/pmd/co/PMD_0000849> | mechanical property analyzing process | `skos:broadMatch` | No class for strain rate. Impact testing process (PMD_0000788) measures absorbed energy with a pendulum or drop weight. |
| `dyn:DynamicTest` | PMDco 2.0.8 | <https://w3id.org/pmd/co/MechanicalTestingProcess> | Mechanical Testing Process | `skos:broadMatch` | No class for strain rate. |
| `dyn:DynamicTest` | MTO 4.0.2 | <https://gitlab.com/kupferdigital/ontologies/mechanical-testing-ontology/MechanicalTesting> | MechanicalTesting | `skos:broadMatch` | No class for strain rate; ImpactTest is a toughness test. |
| `dyn:CompressionTest` | PMDco 3.1.2 | <https://w3id.org/pmd/co/PMD_0000581> | compression testing process | `skos:closeMatch` |  |
| `dyn:CompressionTest` | PMDco 2.0.8 | <https://w3id.org/pmd/co/MechanicalTestingProcess> | Mechanical Testing Process | `skos:broadMatch` | No class for a loading mode. |
| `dyn:CompressionTest` | MTO 4.0.2 | <https://gitlab.com/kupferdigital/ontologies/mechanical-testing-ontology/CompressionTest> | CompressionTest | `skos:closeMatch` |  |
| `dyn:TensileTest` | PMDco 3.1.2 | <https://w3id.org/pmd/co/PMD_0000974> | tensile testing process | `skos:closeMatch` | The class TTO 3.0.0 uses for the test itself. |
| `dyn:TensileTest` | PMDco 2.0.8 | <https://w3id.org/pmd/co/MechanicalTestingProcess> | Mechanical Testing Process | `skos:broadMatch` | No class for a loading mode; TTO 2.0.1 adds the tensile test below this class. |
| `dyn:TensileTest` | TTO 2.0.1 | <https://w3id.org/pmd/tto/TensileTest> | Tensile Test | `skos:closeMatch` | Only in TTO 2.0.1. TTO 3.0.0 has no class for the test and uses PMDco's tensile testing process. |
| `dyn:TensileTest` | TTO 3.0.0 | <https://w3id.org/pmd/tto/TTO_0000054> | tensile test method | `skos:relatedMatch` | The plan the test follows (ISO 6892-1), not the test. |
| `dyn:TensileTest` | MTO 4.0.2 | <https://gitlab.com/kupferdigital/ontologies/mechanical-testing-ontology/TensileTest> | TensileTest | `skos:closeMatch` |  |
| `dyn:QuasistaticTest` | PMDco 3.1.2 | <https://w3id.org/pmd/co/PMD_0000849> | mechanical property analyzing process | `skos:broadMatch` | No class for strain rate. |
| `dyn:QuasistaticTest` | PMDco 2.0.8 | <https://w3id.org/pmd/co/MechanicalTestingProcess> | Mechanical Testing Process | `skos:broadMatch` | No class for strain rate. |
| `dyn:QuasistaticTest` | MTO 4.0.2 | <https://gitlab.com/kupferdigital/ontologies/mechanical-testing-ontology/MechanicalTesting> | MechanicalTesting | `skos:broadMatch` | No class for strain rate. |
| `dyn:SHPBCompression` | PMDco 3.1.2 | <https://w3id.org/pmd/co/PMD_0000581> | compression testing process | `skos:broadMatch` | No class for a split Hopkinson bar test; only the loading mode is shared. |
| `dyn:SHPBCompression` | PMDco 2.0.8 | <https://w3id.org/pmd/co/MechanicalTestingProcess> | Mechanical Testing Process | `skos:broadMatch` | No class for a split Hopkinson bar test. |
| `dyn:SHPBCompression` | MTO 4.0.2 | <https://gitlab.com/kupferdigital/ontologies/mechanical-testing-ontology/CompressionTest> | CompressionTest | `skos:broadMatch` | No class for a split Hopkinson bar test. |
| `dyn:CharacterizationTest` | PMDco 3.1.2 | <https://w3id.org/pmd/co/PMD_0000957> | structural property analyzing process | `skos:narrowMatch` | The PMDco class covers structure and morphology; the DynaMat class also covers other material properties. |
| `dyn:CharacterizationTest` | PMDco 2.0.8 | <https://w3id.org/pmd/co/AnalysingProcess> | Analysing Process | `skos:broadMatch` | Microscopy Process covers only the microscopy subclasses. |
| `dyn:CharacterizationTest` | MTO 4.0.2 | <https://purl.matolab.org/mseo/mid/Experiment> | Experiment | `skos:broadMatch` |  |
| `dyn:SHPBAnalysisActivity` | PMDco 3.1.2 | <https://w3id.org/pmd/co/PMD_0000583> | computing process | `skos:broadMatch` | No class for the reduction of a test's signals. |
| `dyn:SHPBAnalysisActivity` | MTO 4.0.2 | <https://purl.matolab.org/mseo/mid/ActOfAnalysing> | ActOfAnalysing | `skos:broadMatch` | No class for the reduction of bar signals. |
| `dyn:ShiftSearchActivity` | PMDco 3.1.2 | <https://w3id.org/pmd/co/PMD_0000583> | computing process | `skos:broadMatch` | No class for a pulse alignment or a parameter search. |
| `dyn:ShiftSearchActivity` | MTO 4.0.2 | <https://purl.matolab.org/mseo/mid/ActOfAnalysing> | ActOfAnalysing | `skos:broadMatch` | No class for a pulse alignment. |
| `dyn:CalibrationActivity` | PMDco 3.1.2 | <https://w3id.org/pmd/co/PMD_0000583> | computing process | `skos:broadMatch` | Calibration process (PMD_0001039) is not a match: it compares an instrument with a reference standard, this fits a material model. |
| `dyn:EnsembleAggregationActivity` | PMDco 3.1.2 | <https://w3id.org/pmd/co/PMD_0000583> | computing process | `skos:broadMatch` | No class for the aggregation of repeated fits. |
| `dyn:SHPBSimulationActivity` | PMDco 3.1.2 | <https://w3id.org/pmd/co/PMD_0000933> | simulation process | `skos:broadMatch` | No finite element or SHPB simulation class. |
| `dyn:SHPBSimulationActivity` | PMDco 2.0.8 | <https://w3id.org/pmd/co/SimulationProcess> | Simulation Process | `skos:broadMatch` |  |
| `dyn:Specimen` | PMDco 3.1.2 | <http://purl.obolibrary.org/obo/OBI_0000067> | evaluant role | `skos:relatedMatch` | PMDco 3.x has no specimen class: a specimen is an object (BFO_0000030) that bears a role in an assay. Test piece role (PMD_0000975) is deprecated in 3.1.2. |
| `dyn:Specimen` | PMDco 2.0.8 | <https://w3id.org/pmd/co/Specimen> | Specimen | `skos:closeMatch` | Object designed for a specific analysis. |
| `dyn:Specimen` | PMDco 2.0.8 | <https://w3id.org/pmd/co/TestPiece> | Test Piece | `skos:narrowMatch` | Prepared to set dimensions for a given test; disjoint from Specimen in PMDco. |
| `dyn:Specimen` | MTO 4.0.2 | <https://purl.matolab.org/mseo/mid/Specimen> | Specimen | `skos:closeMatch` |  |
| `dyn:Material` | PMDco 3.1.2 | <https://w3id.org/pmd/co/PMD_0000000> | material | `skos:closeMatch` | A dyn:Material individual is a grade shared by many specimens; a PMDco material is a portion of matter. Holds for its subclasses too, so none is an exact match. |
| `dyn:Material` | PMDco 2.0.8 | <https://w3id.org/pmd/co/EngineeredMaterial> | Engineered Material | `skos:closeMatch` |  |
| `dyn:Metal` | PMDco 3.1.2 | <https://w3id.org/pmd/co/PMD_0000852> | metal | `skos:closeMatch` |  |
| `dyn:Metal` | PMDco 2.0.8 | <https://w3id.org/pmd/co/EngineeredMaterial> | Engineered Material | `skos:broadMatch` | No material families in 2.0.8. |
| `dyn:SteelAlloy` | PMDco 3.1.2 | <https://w3id.org/pmd/co/PMD_0020096> | steel | `skos:closeMatch` | dyn:SteelAlloy is defined as iron-based alloys, slightly wider than steel. |
| `dyn:SteelAlloy` | PMDco 2.0.8 | <https://w3id.org/pmd/co/EngineeredMaterial> | Engineered Material | `skos:broadMatch` | No material families in 2.0.8. |
| `dyn:AluminiumAlloy` | PMDco 3.1.2 | <https://w3id.org/pmd/co/PMD_0020186> | aluminium alloy | `skos:closeMatch` |  |
| `dyn:AluminiumAlloy` | PMDco 2.0.8 | <https://w3id.org/pmd/co/EngineeredMaterial> | Engineered Material | `skos:broadMatch` | No material families in 2.0.8. |
| `dyn:TitaniumAlloy` | PMDco 3.1.2 | <https://w3id.org/pmd/co/PMD_0020189> | titanium alloy | `skos:closeMatch` |  |
| `dyn:TitaniumAlloy` | PMDco 2.0.8 | <https://w3id.org/pmd/co/EngineeredMaterial> | Engineered Material | `skos:broadMatch` | No material families in 2.0.8. |
| `dyn:Polymer` | PMDco 3.1.2 | <https://w3id.org/pmd/co/PMD_0000888> | polymer | `skos:closeMatch` |  |
| `dyn:Polymer` | PMDco 2.0.8 | <https://w3id.org/pmd/co/EngineeredMaterial> | Engineered Material | `skos:broadMatch` | No material families in 2.0.8. |
| `dyn:Composite` | PMDco 3.1.2 | <https://w3id.org/pmd/co/PMD_0000577> | composite | `skos:closeMatch` | An object aggregate in PMDco, not a material. |
| `dyn:Composite` | PMDco 2.0.8 | <https://w3id.org/pmd/co/EngineeredMaterial> | Engineered Material | `skos:broadMatch` | No material families in 2.0.8. |
| `dyn:SpecimenBatchID` | PMDco 3.1.2 | <https://w3id.org/pmd/co/PMD_0020138> | lot | `skos:closeMatch` | The lot is the specimens themselves; the DynaMat term is the record that identifies them. |
| `dyn:Equipment` | PMDco 3.1.2 | <https://w3id.org/pmd/co/PMD_0000602> | device | `skos:closeMatch` |  |
| `dyn:Equipment` | PMDco 2.0.8 | <https://w3id.org/pmd/co/ProcessingNode> | Processing Node | `skos:closeMatch` | A prov:Agent in PMDco 2.x; DynaMat equipment is a prov:Entity. |
| `dyn:Equipment` | MTO 4.0.2 | <https://spec.industrialontologies.org/ontology/core/Core/PieceOfEquipment> | PieceOfEquipment | `skos:closeMatch` |  |
| `dyn:Bar` | PMDco 3.1.2 | <https://w3id.org/pmd/co/PMD_0000602> | device | `skos:broadMatch` | No class for a bar of a Hopkinson apparatus. |
| `dyn:Bar` | PMDco 2.0.8 | <https://w3id.org/pmd/co/ProcessingNode> | Processing Node | `skos:broadMatch` | No class for a bar of a Hopkinson apparatus. |
| `dyn:Bar` | MTO 4.0.2 | <https://spec.industrialontologies.org/ontology/core/Core/PieceOfEquipment> | PieceOfEquipment | `skos:broadMatch` | Striker is the pendulum part that touches the test piece, not a striker bar. |
| `dyn:MeasurementEquipment` | PMDco 3.1.2 | <https://w3id.org/pmd/co/PMD_0000602> | device | `skos:broadMatch` | No class for measuring devices as a group. |
| `dyn:MeasurementEquipment` | PMDco 2.0.8 | <https://w3id.org/pmd/co/MeasuringDevice> | Measuring Device | `skos:closeMatch` |  |
| `dyn:MeasurementEquipment` | MTO 4.0.2 | <https://purl.matolab.org/mseo/mid/MeasurementDevice> | MeasurementDevice | `skos:closeMatch` |  |
| `dyn:StrainGauge` | PMDco 3.1.2 | <https://w3id.org/pmd/co/PMD_0000602> | device | `skos:broadMatch` | No strain gauge class; load cell (PMD_0000820) and extensometer (PMD_0000636) are its nearest siblings. |
| `dyn:StrainGauge` | PMDco 2.0.8 | <https://w3id.org/pmd/co/MeasuringDevice> | Measuring Device | `skos:broadMatch` | No strain gauge class. |
| `dyn:StrainGauge` | MTO 4.0.2 | <https://purl.matolab.org/mseo/mid/MeasurementDevice> | MeasurementDevice | `skos:broadMatch` | No strain gauge class. |
| `dyn:PulseShaper` | PMDco 3.1.2 | <https://w3id.org/pmd/co/PMD_0000602> | device | `skos:broadMatch` | No class for a consumable that shapes the loading pulse. |
| `dyn:PulseShaper` | PMDco 2.0.8 | <https://w3id.org/pmd/co/ProcessingNode> | Processing Node | `skos:broadMatch` | Its definition includes accessories of a test. |
| `dyn:PulseShaper` | MTO 4.0.2 | <https://spec.industrialontologies.org/ontology/core/Core/PieceOfEquipment> | PieceOfEquipment | `skos:broadMatch` | No class for a pulse shaper. |
| `dyn:DataSeries` | PMDco 3.1.2 | <https://w3id.org/pmd/co/PMD_0000992> | time series | `skos:closeMatch` | A processed series may also be read against another series, such as stress against strain. |
| `dyn:DataSeries` | PMDco 2.0.8 | <https://w3id.org/pmd/co/ValueObject> | Value Object | `skos:broadMatch` | A value object may hold a complex data structure; no class for a series. |
| `dyn:DataSeries` | MTO 4.0.2 | <https://gitlab.com/kupferdigital/ontologies/mechanical-testing-ontology/ProcessDataSet> | ProcessDataSet | `skos:closeMatch` | Parent of the raw and the analysed data set, as dyn:DataSeries is of its two. |
| `dyn:RawSignal` | PMDco 3.1.2 | <http://purl.obolibrary.org/obo/IAO_0000109> | measurement datum | `skos:broadMatch` | 3.x has no primary data class; the kind of datum carries the split. |
| `dyn:RawSignal` | PMDco 2.0.8 | <https://w3id.org/pmd/co/PrimaryData> | Primary Data | `skos:closeMatch` | A data scope added to a value object as a second type; the DynaMat class is the series itself. |
| `dyn:RawSignal` | MTO 4.0.2 | <https://gitlab.com/kupferdigital/ontologies/mechanical-testing-ontology/RawDataSet> | RawDataSet | `skos:closeMatch` | A data set may hold several signals. MTO leaves its definition empty. |
| `dyn:ProcessedData` | PMDco 3.1.2 | <https://w3id.org/pmd/co/PMD_0025035> | calculation datum | `skos:broadMatch` | 3.x has no secondary data class; a calculation datum is the output of a computing process. |
| `dyn:ProcessedData` | PMDco 2.0.8 | <https://w3id.org/pmd/co/SecondaryData> | Secondary Data | `skos:closeMatch` | Defined for characteristic values computed from primary data; DynaMat applies it to whole series. |
| `dyn:ProcessedData` | MTO 4.0.2 | <https://gitlab.com/kupferdigital/ontologies/mechanical-testing-ontology/AnalysedDataSet> | AnalysedDataSet | `skos:closeMatch` | A data set may hold several series. MTO leaves its definition empty. |
| `dyn:AnalysisFile` | PMDco 3.1.2 | <https://nfdi.fiz-karlsruhe.de/ontology/NFDI_0000027> | file data item | `skos:closeMatch` | An NFDIcore term that PMDco 3.1.2 includes. |
| `dyn:AnalysisFile` | PMDco 2.0.8 | <https://w3id.org/pmd/co/DigitalEntity> | Digital Entity | `skos:broadMatch` | No file class; Dataset is data published in one or more files. |
| `dyn:JCParameterCard` | PMDco 3.1.2 | <http://purl.obolibrary.org/obo/IAO_0001000> | data collection | `skos:broadMatch` | No class for a fitted parameter set. |
| `dyn:JCParameterCard` | PMDco 2.0.8 | <https://w3id.org/pmd/co/SecondaryData> | Secondary Data | `skos:broadMatch` | The fitted values are computed from primary data; no class for a parameter set. |
| `dyn:ZAParameterCard` | PMDco 3.1.2 | <http://purl.obolibrary.org/obo/IAO_0001000> | data collection | `skos:broadMatch` | No class for a fitted parameter set. |
| `dyn:ZAParameterCard` | PMDco 2.0.8 | <https://w3id.org/pmd/co/SecondaryData> | Secondary Data | `skos:broadMatch` | The fitted values are computed from primary data; no class for a parameter set. |
| `dyn:EnsembleAggregationCard` | PMDco 3.1.2 | <http://purl.obolibrary.org/obo/IAO_0001000> | data collection | `skos:broadMatch` | No class for a consensus over repeated fits. |
| `dyn:EnsembleAggregationCard` | PMDco 2.0.8 | <https://w3id.org/pmd/co/SecondaryData> | Secondary Data | `skos:broadMatch` | The fitted values are computed from primary data; no class for a parameter set. |
| `dyn:User` | PMDco 3.1.2 | <http://purl.obolibrary.org/obo/NCBITaxon_9606> | Homo sapiens | `skos:broadMatch` | A person is a material entity in 3.x, not an agent; the operator is a role the person bears. |
| `dyn:User` | PMDco 2.0.8 | <https://w3id.org/pmd/co/Operator> | Operator | `skos:narrowMatch` | Operates a machine or device; a dyn:User may only analyse data. |
| `dyn:User` | MTO 4.0.2 | <https://spec.industrialontologies.org/ontology/core/Core/Person> | Person | `skos:broadMatch` |  |
| `dyn:Laboratory` | PMDco 3.1.2 | <http://purl.obolibrary.org/obo/OBI_0000245> | organization | `skos:broadMatch` | No laboratory class in 3.1.2 (2.0.8 had one). |
| `dyn:Laboratory` | PMDco 2.0.8 | <https://w3id.org/pmd/co/Laboratory> | Laboratory | `skos:closeMatch` |  |
| `dyn:Laboratory` | MTO 4.0.2 | <https://spec.industrialontologies.org/ontology/core/Core/Organization> | Organization | `skos:broadMatch` | No laboratory class. |
| `dyn:SoftwareModel` | PMDco 3.1.2 | <http://purl.obolibrary.org/obo/IAO_0000010> | software | `skos:closeMatch` | A plan specification in IAO; DynaMat also makes it a prov:SoftwareAgent. |
| `dyn:SoftwareModel` | PMDco 2.0.8 | <https://w3id.org/pmd/co/ProcessingNode> | Processing Node | `skos:broadMatch` | Its definition includes software applications. |
| `dyn:SoftwareModel` | MTO 4.0.2 | <https://purl.matolab.org/mseo/mid/Software> | Software | `skos:closeMatch` | A material artifact in MTO 4.x. |
| `dyn:performedOn` | PMDco 3.1.2 | <http://purl.obolibrary.org/obo/OBI_0000293> | has specified input | `skos:broadMatch` | The DynaMat property only takes the specimen. |
| `dyn:performedOn` | PMDco 2.0.8 | <https://w3id.org/pmd/co/input> | input | `skos:broadMatch` | Both are subproperties of prov:used. |
| `dyn:hasMaterial` | PMDco 2.0.8 | <https://w3id.org/pmd/co/composedOf> | composed of | `skos:broadMatch` |  |
| `dyn:hasDataSeries` | PMDco 3.1.2 | <http://purl.obolibrary.org/obo/OBI_0000299> | has specified output | `skos:broadMatch` | The DynaMat property only takes a data series. |
| `dyn:hasDataSeries` | PMDco 2.0.8 | <https://w3id.org/pmd/co/output> | output | `skos:broadMatch` |  |
| `dyn:hasAnalysis` | PMDco 3.1.2 | <http://purl.obolibrary.org/obo/BFO_0000063> | precedes | `skos:broadMatch` | Gives the order only; that the analysis is the test's current one is not expressible. |
| `dyn:hasAnalysis` | PMDco 2.0.8 | <https://w3id.org/pmd/co/nextProcess> | next process | `skos:broadMatch` | Gives the order only. |

MTO publishes no labels; the local name of the IRI is given.

## Terms with no match

Terms with only a broader or a related match are in the table above, with the reason in the note.

| Target | DynaMat terms | Reason |
|---|---|---|
| PMDco 3.1.2 | `dyn:PulseWindow` | No class for a segment of a signal. |
| PMDco 3.1.2 | `dyn:MaterialModel` | No class for a constitutive model or for an equation; only the parent, information content entity, would apply. |
| PMDco 3.1.2 | `dyn:ScienceTrustCard` | No class for the assessment of a finished test. OBI_0002201 (determination if assay will provide reliable results) is a process, not its record. The card reuses W3C DQV directly. |
| PMDco 3.1.2 | `dyn:hasMaterial` | No property from an object to its material grade; 'has part' would need a portion of matter, not a grade. |
| PMDco 3.1.2 | `dyn:derivedFrom` | Derives from (RO_0001000) holds between material entities only. Derivation of data runs through the process: input, then output. |
| PMDco 2.0.8 | `dyn:SHPBAnalysisActivity`, `dyn:ShiftSearchActivity`, `dyn:CalibrationActivity`, `dyn:EnsembleAggregationActivity` | Analysing Process means gaining new measurements; no class for a computation on existing data other than a simulation. |
| PMDco 2.0.8 | `dyn:SpecimenBatchID` | No class for a batch or lot. |
| PMDco 2.0.8 | `dyn:PulseWindow` | No class for a segment of a signal. |
| PMDco 2.0.8 | `dyn:MaterialModel` | No class for a constitutive model; Regression is an algorithm, not the fitted equation. |
| PMDco 2.0.8 | `dyn:ScienceTrustCard` | No class for a quality assessment; Metadata is what enables one, not its result. |
| PMDco 2.0.8 | `dyn:derivedFrom` | No property of its own; both ontologies use prov:wasDerivedFrom. |
| TTO 3.0.0 | All 47 compared terms except `dyn:TensileTest` | Outside its scope: its own terms are the quantities, the method and the result of a tensile test; everything else is taken from PMDco. |
| MTO 4.0.2 | `dyn:CalibrationActivity`, `dyn:EnsembleAggregationActivity` | No class for fitting a material model; MTO's calibration terms concern instruments. |
| MTO 4.0.2 | `dyn:SHPBSimulationActivity` | No simulation class. |
| MTO 4.0.2 | `dyn:Material`, `dyn:Metal`, `dyn:SteelAlloy`, `dyn:AluminiumAlloy`, `dyn:TitaniumAlloy`, `dyn:Polymer`, `dyn:Composite` | No class for a material or a material family; MTO describes the test and the properties it gives. |
| MTO 4.0.2 | `dyn:SpecimenBatchID` | No class for a batch or lot. |
| MTO 4.0.2 | `dyn:PulseWindow` | No class for a segment of a signal. |
| MTO 4.0.2 | `dyn:AnalysisFile` | No file class in 4.0.2 (2.1.6 had one). |
| MTO 4.0.2 | `dyn:MaterialModel` | No class for a constitutive model. |
| MTO 4.0.2 | `dyn:JCParameterCard`, `dyn:ZAParameterCard`, `dyn:EnsembleAggregationCard` | No class for a fitted parameter set. |
| MTO 4.0.2 | `dyn:ScienceTrustCard` | No class for a quality assessment of a test. |
| MTO 4.0.2 | `dyn:performedOn`, `dyn:hasMaterial`, `dyn:hasDataSeries`, `dyn:derivedFrom`, `dyn:hasAnalysis` | MTO 4.0.2 declares no object properties. |
