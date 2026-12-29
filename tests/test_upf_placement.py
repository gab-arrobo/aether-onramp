# SPDX-FileCopyrightText: 2026-present Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the node an additional UPF runs on and the slice it serves:
the `node`, `iface` and `slice` keys of core.upf.instances, and the values of
the simapp that provisions the slice."""

import copy
import json
import os
import sys

import jinja2
import pytest
import yaml

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "deps", "common", "roles", "preflight", "filter_plugins"))

from ansible.errors import AnsibleFilterError  # noqa: E402
import upf_networks as un  # noqa: E402

NODES = {"node1": "eno1", "node2": "ens5"}
SLICE = {"sst": 2, "sd": "010205", "imsi-start": "001010100007600", "imsi-end": "001010100007699",
         "opc": "a1" * 16, "key": "b2" * 16, "sequenceNumber": "16f3b3f70fc2"}


def resolve(instance=None, networks=None, name="1", strict=True, nodes=NODES, others=None, **core):
    inst = {"access": {"ip": "192.168.252.6"}, "core": {"ip": "192.168.250.6"}, "ue_ip_pool": "192.168.101.0/24"}
    inst.update(instance or {})
    cfg = dict({"networks": networks or {}, "upf": {"instances": dict({name: inst}, **(others or {}))}}, **core)
    return un.resolve_upf_networks(copy.deepcopy(cfg), "eno1", {"access": "10.0.0.0/24"}, strict=strict, master="node1", nodes=nodes)


def fails(*fragments, **kw):
    with pytest.raises(AnsibleFilterError) as info:
        resolve(**kw)
    for fragment in fragments:
        assert fragment in str(info.value), str(info.value)


# ---------------------------------------------------------------- node

def test_runs_on_the_master_unless_told_otherwise():
    for inst in ({}, {"node": "node1"}):
        u = resolve(inst)["instances"]["1"]
        assert (u["node"], u["remote"]) == ("node1", False)
        assert u["access"]["iface"] == u["core"]["iface"] == "eno1"


def test_worker_uses_its_own_interface_and_the_masters_gateway():
    r = resolve({"node": "node2"})
    u = r["instances"]["1"]
    assert (u["node"], u["remote"]) == ("node2", True)
    assert u["access"]["iface"] == u["core"]["iface"] == "ens5"
    assert u["access"]["gateway"] == "192.168.252.1" and u["access"]["host_gateway"] is True
    assert r["networks"]["access"]["parent"] == "eno1" and r["networks"]["access"]["on_master"] is True
    assert r["instances"]["default"]["access"]["iface"] == "eno1"


def test_worker_interface_precedence():
    nets = {"access": {"iface": "eno9"}, "core": {"iface": "eno9", "vlan": 7}}
    u = resolve({"node": "node2", "core": {"ip": "192.168.250.6", "iface": "ens8"}}, nets)["instances"]["1"]
    assert u["access"]["iface"] == "eno9" and u["core"]["iface"] == "ens8"
    u = resolve({"node": "node2"}, {"core": {"vlan": 7}})["instances"]["1"]
    assert u["core"]["iface"] == "ens5.7"


def test_network_only_a_worker_uses_is_not_the_masters_concern():
    nets = {"n3b": {"iface": "ens8", "subnet": "10.7.0.0/24", "gateway": "10.7.0.1", "ran_subnet": "10.9.0.0/24"}}
    r = resolve({"node": "node2", "access": {"network": "n3b"}}, nets)
    assert r["networks"]["n3b"]["on_master"] is False
    assert r["networks"]["core"]["on_master"] is True


def test_node_errors():
    fails("core.upf.instances.1.node: 'nodeX' is not a cluster node", "node1, node2", instance={"node": "nodeX"})
    fails("core.upf.instances.1.node", "dpdk", instance={"node": "node2", "mode": "dpdk", "access": {"network": "a2"}, "core": {"network": "c2"}},
          networks={"a2": {"subnet": "10.7.0.0/24", "resource_name": "r/a"}, "c2": {"subnet": "10.8.0.0/24", "resource_name": "r/c"}})
    fails("host-device is only supported for a UPF on the master", instance={"node": "node2", "access": {"network": "n3b"}},
          networks={"n3b": {"iface": "ens8", "subnet": "10.7.0.0/24", "gateway": "10.7.0.1", "attach": "host-device"}})
    fails("access.iface", "only applies to a UPF on a node other than the master", instance={"access": {"iface": "ens8"}})
    fails("no IPv4 default route", instance={"node": "node2"}, nodes={"node1": "eno1", "node2": ""})
    fails("core.upf.instances.default.node", others={"default": {"node": "node2"}})


def test_non_strict_accepts_an_unknown_node():
    assert resolve({"node": "gone"}, strict=False)["instances"]["1"]["remote"] is True


# ---------------------------------------------------------------- slice

def test_slice_facts_hold_no_keys():
    r = resolve({"slice": SLICE})
    assert r["instances"]["1"]["slice"] == {"sst": 2, "sd": "010205"}
    assert SLICE["key"] not in json.dumps(r) and SLICE["opc"] not in json.dumps(r)
    assert resolve()["instances"]["1"]["slice"] is None


@pytest.mark.parametrize("change, fragment", [
    ({"sst": 256}, "slice.sst"), ({"sst": True}, "slice.sst"), ({"sst": None}, "slice.sst"),
    ({"sd": 4229}, "quoted string"), ({"sd": "12"}, "slice.sd"), ({"sd": "FFFFFF"}, "leave sd out"),
    ({"imsi-start": 1010100007600}, "slice.imsi-start: must be a quoted string"), ({"imsi-end": "00101"}, "slice.imsi-end"),
    ({"imsi-end": "001010100007599"}, "before imsi-start"), ({"msisdn-start": "msisdn-9000000101"}, "slice.msisdn-end"),
    ({"key": 5122}, "slice.key"), ({"opc": "zz"}, "slice.opc"), ({"sequenceNumber": None}, "slice.sequenceNumber"),
    ({"imsis": []}, "unknown key"),
])
def test_slice_errors(change, fragment):
    fails(fragment, instance={"slice": dict(SLICE, **change)})


def test_slice_needs_a_dnn_without_operator_identifier():
    dnn = "internet.mnc001.mcc001.gprs"
    fails("core.upf.instances.1.dnn", "Operator Identifier", "'internet'", instance={"slice": SLICE, "dnn": dnn})
    assert resolve({"dnn": dnn})["instances"]["1"]["dnn"] == dnn


def test_slices_must_be_told_apart():
    def other(**kw):
        return {"2": dict({"access": {"ip": "192.168.252.7"}, "core": {"ip": "192.168.250.7"}, "ue_ip_pool": "192.168.102.0/24", "slice": SLICE}, **kw)}
    fails("has the S-NSSAI and DNN of '1'", instance={"slice": SLICE}, others=other())
    resolve({"slice": SLICE}, others=other(dnn="edge"))
    resolve({"slice": SLICE}, others=other(slice=dict(SLICE, sst=3)))
    fails("provisioned with the core", others={"default": {"slice": SLICE}})


# ---------------------------------------------------------------- catalog

def test_catalog_describes_the_instance_keys():
    with open(os.path.join(ROOT, "catalog", "5gc.yaml")) as f:
        upf = yaml.safe_load(f)["schema"]["properties"]["upf"]
    props = upf["properties"]["instances"]["additionalProperties"]["properties"]
    assert set(props) == un._INSTANCE_KEYS
    assert set(props["access"]["properties"]) == set(props["core"]["properties"]) == un._SIDE_KEYS
    assert set(props["slice"]["properties"]) == un._SLICE_KEYS
    assert props["mode"]["enum"] == list(un._MODES) and "enum" not in props["slice"]


# ---------------------------------------------------------------- templates

def render(path, **kw):
    env = jinja2.Environment(trim_blocks=True, undefined=jinja2.ChainableUndefined)
    env.filters.update(un.FilterModule().filters())
    env.filters.update({"to_json": __import__("json").dumps, "ternary": lambda v, a, b: a if v else b})
    env.tests["match"] = lambda v, p: __import__("re").match(p, v) is not None
    with open(os.path.join(ROOT, path)) as f:
        return yaml.safe_load(env.from_string(f.read()).render(**kw))


def load(path):
    with open(os.path.join(ROOT, path)) as f:
        return yaml.safe_load(f)


UPF_VALUES = "deps/5gc/roles/upf/templates/upf-5g-values.yaml"
UPF_NODE = {"upf_node_label": "node2.example", "upf_node": {"ansible_host": "10.0.0.2", "ansible_default_ipv4": {"address": "10.1.0.2"}}}


def simapp_config(core, path, **kw):
    out = render(path, core=core, provisioned_at="2026-01-01T00:00:00", **kw)
    return out["omec-sub-provision"]["config"]["simapp"]["cfgFiles"]["simapp.yaml"]["configuration"]


def test_simapp_provisions_the_slice():
    def config(**change):
        sl = {k: v for k, v in dict(SLICE, **change).items() if v is not None}
        inst = {"slice": sl, "dnn": "edge", "ue_ip_pool": "192.168.101.0/24"}
        return simapp_config({"upf": {"instances": {"1": inst}}}, UPF_VALUES, upf=resolve(inst)["instances"]["1"], **UPF_NODE)
    cfg = config()
    (sub,), (group,), (sl,) = cfg["subscribers"], cfg["device-groups"], cfg["network-slices"]
    assert (sub["ueId-start"], sub["ueId-end"], sub["plmnId"]) == (SLICE["imsi-start"], SLICE["imsi-end"], "00101")
    assert (sub["opc"], sub["key"], sub["sequenceNumber"]) == (SLICE["opc"], SLICE["key"], SLICE["sequenceNumber"])
    assert (group["imsi-start"], group["imsi-end"]) == (SLICE["imsi-start"], SLICE["imsi-end"]) and "msisdn-start" not in group
    assert (group["ip-domains"][0]["dnn"], group["ip-domains"][0]["ue-ip-pool"]) == ("edge", "192.168.101.0/24")
    assert sl["slice-id"] == {"sst": 2, "sd": "010205"} and sl["site-device-group"] == [group["name"]] == ["aether-upf-1"]
    assert sl["site-info"]["upf"] == {"upf-name": "upf.aether-upf-1.svc.cluster.local", "upf-port": 8805}
    cfg = config(sd=None, plmn={"mcc": "208", "mnc": "93"}, gnbs=[{"name": "gnb9", "tac": 9}])
    assert cfg["network-slices"][0]["slice-id"] == {"sst": 2} and cfg["subscribers"][0]["plmnId"] == "20893"
    assert cfg["network-slices"][0]["site-info"]["gNodeBs"] == [{"name": "gnb9", "tac": 9}]


def test_upf_blueprint_fits_the_core_and_gnbsim():
    """The slice of vars/main-upf.yml shares nothing with the core's, and has the
    UEs gNBsim starts for it, with their keys."""
    core = load("vars/main-upf.yml")["core"]
    instances = un.resolve_upf_networks(core, strict=False)["instances"]
    host = {"ansible_host": "10.0.0.1", "ansible_default_ipv4": {"address": "10.0.0.1"}}
    ours = simapp_config(core, UPF_VALUES, upf=instances["1"], **UPF_NODE)
    theirs = simapp_config(core, core["values_file"], upf=instances["default"], **host)
    (sub,), (group,), (sl,) = ours["subscribers"], ours["device-groups"], ours["network-slices"]
    assert all(sub["ueId-start"] > s["ueId-end"] or sub["ueId-end"] < s["ueId-start"] for s in theirs["subscribers"])
    assert not {group["msisdn-start"], group["msisdn-end"]} & set(theirs["device-groups"][0]["msisdns"])
    assert int(group["msisdn-end"][7:]) - int(group["msisdn-start"][7:]) == int(group["imsi-end"]) - int(group["imsi-start"])
    # apart from what tells them apart, it is the slice of the built-in UPF
    default, own = theirs["network-slices"][0], copy.deepcopy(sl)
    assert own["application-filtering-rules"] == default["application-filtering-rules"]
    assert own["site-info"]["gNodeBs"] == default["site-info"]["gNodeBs"] and own["site-info"]["plmn"] == default["site-info"]["plmn"]
    assert group["ip-domains"][0]["ue-dnn-qos"] == theirs["device-groups"][0]["ip-domains"][-1]["ue-dnn-qos"]

    gnbsim = load("deps/gnbsim/config/gnbsim-upf-2.yaml")["configuration"]
    served = gnbsim["gnbs"]["gnb1"]["supportedTaList"][0]["broadcastPlmnList"][0]["taiSliceSupportList"][0]
    # the gNBsim config leaves the SD unquoted, which YAML 1.1 reads as octal
    assert (served["sst"], served["sd"]) == (sl["slice-id"]["sst"], int(sl["slice-id"]["sd"], 8))
    for profile in gnbsim["profiles"] + list(gnbsim["customProfiles"].values()):
        assert sub["ueId-start"] <= profile["startImsi"], profile["profileName"]
        assert int(profile["startImsi"]) + profile["ueCount"] - 1 <= int(sub["ueId-end"]), profile["profileName"]
        assert all(profile[k] == sub[k] for k in ("opc", "key", "sequenceNumber")), profile["profileName"]


def upf_values(instances):
    return render(UPF_VALUES, upf=instances["1"], core={}, **UPF_NODE)


def test_release_holds_only_the_upf_and_its_simapp():
    """The sd-core chart enables the core, the UPF and the simapp by default."""
    v = upf_values(resolve()["instances"])
    assert v["5g-control-plane"] == {"enable5G": False} and v["omec-control-plane"] == {"enable4G": False}
    assert v["5g-ran-sim"] == {"enable": False} and v["omec-user-plane"]["enable"] is True
    assert v["omec-sub-provision"] == {"enable": False}  # no slice


def test_upf_values_follow_the_node():
    v = upf_values(resolve({"node": "node2"})["instances"])["omec-user-plane"]
    assert v["nodeSelectors"] == {"enabled": True, "label": "kubernetes.io/hostname", "value": "node2.example"}
    assert [r["to"] for r in v["config"]["upf"]["routes"]][:2] == ["10.1.0.2", "10.0.0.2"]
    assert v["config"]["upf"]["access"]["iface"] == "ens5"
    assert upf_values(resolve()["instances"])["omec-user-plane"]["nodeSelectors"] == {"enabled": True}


def test_additional_upfs_use_the_chart_of_the_core():
    """The role falls back to the chart of the core role, and nothing offers one for UPFs alone."""
    role = load("deps/5gc/roles/upf/defaults/main.yml")["core"]
    assert role["helm"] == load("deps/5gc/roles/core/defaults/main.yml")["core"]["helm"]
    assert "helm" not in role["upf"] and "helm" not in load("vars/main-upf.yml")["core"]["upf"]
    assert "helm" not in load("catalog/5gc.yaml")["schema"]["properties"]["upf"]["properties"]
