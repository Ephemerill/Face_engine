import QtQuick
import "."

// Compact performance readout: per-stage latency and which accelerator runs it.
Rectangle {
    id: sc
    readonly property var st: backend.stats
    readonly property var dev: st.devices || ({})
    height: col.implicitHeight + 24
    radius: 10
    color: Theme.group

    function devName(d) {
        if (!d) return "—"
        if (d.indexOf("NPU") >= 0) return "NPU"
        if (d.indexOf("GPU.0") >= 0) return "Intel GPU"
        if (d.indexOf("trt") >= 0) return "RTX · TensorRT"
        if (d.indexOf("cuda") >= 0) return "RTX · CUDA"
        if (d === "off") return "off"
        return "CPU"
    }

    Column {
        id: col
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.margins: 12
        spacing: 7
        Text {
            text: "Pipeline"
            font.family: Theme.font; font.pixelSize: 11; font.weight: Font.DemiBold
            color: Theme.tertiary
        }
        Repeater {
            model: [
                { n: "People + pose", v: sc.st.person, d: sc.dev["person"] },
                { n: "Face detection", v: sc.st.face, d: sc.dev["face det"] },
                { n: "Recognition", v: sc.st.recog, d: sc.dev["adaface"] + " " + sc.dev["arcface"], dual: true },
                { n: "Body re-id", v: sc.st.reid, d: sc.dev["reid"] }
            ]
            delegate: Item {
                width: col.width
                height: 16
                Text {
                    text: modelData.n
                    font.family: Theme.font; font.pixelSize: 12
                    color: Theme.secondary
                    anchors.verticalCenter: parent.verticalCenter
                }
                Row {
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    spacing: 6
                    Text {
                        text: (modelData.v || 0).toFixed(0) + " ms"
                        font.family: Theme.font; font.pixelSize: 12; font.weight: Font.Medium
                        color: Theme.text
                    }
                    Rectangle {
                        height: 15
                        width: dl.implicitWidth + 10
                        radius: 4
                        color: Theme.accentSoft
                        Text {
                            id: dl
                            anchors.centerIn: parent
                            text: modelData.dual ? "RTX + NPU" : sc.devName(modelData.d)
                            font.family: Theme.font; font.pixelSize: 10; font.weight: Font.DemiBold
                            color: Theme.accent
                        }
                    }
                }
            }
        }
    }
}
