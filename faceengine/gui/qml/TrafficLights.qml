import QtQuick
import QtQuick.Window
import "."

// macOS window controls: close / minimise / zoom, glyphs on hover, grey when the window is inactive.
Row {
    id: tl
    spacing: 8
    property bool active: Window.window ? Window.window.active : true
    readonly property var specs: [
        { c: "#FF5F57", b: "#E14640", g: "close" },
        { c: "#FEBC2E", b: "#DFA023", g: "minus" },
        { c: "#28C840", b: "#1DAD2B", g: "expand" }
    ]
    HoverHandler { id: hh }

    Repeater {
        model: tl.specs
        delegate: Rectangle {
            width: 12; height: 12; radius: 6
            color: (tl.active || hh.hovered) ? modelData.c : (Theme.dark ? "#4D4D52" : "#DCDCDF")
            border.width: 0.5
            border.color: (tl.active || hh.hovered) ? modelData.b : (Theme.dark ? "#5A5A5F" : "#CDCDD1")
            Behavior on color { ColorAnimation { duration: 120 } }
            Icon {
                anchors.centerIn: parent
                name: modelData.g
                size: 8
                stroke: 2.2
                color: "#99000000"
                opacity: hh.hovered ? 1 : 0
                Behavior on opacity { NumberAnimation { duration: 100 } }
            }
            MouseArea {
                anchors.fill: parent
                onClicked: {
                    var w = Window.window
                    if (index === 0) w.close()
                    else if (index === 1) w.showMinimized()
                    else w.toggleMax()
                }
            }
        }
    }
}
