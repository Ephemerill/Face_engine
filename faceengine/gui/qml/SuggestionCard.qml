import QtQuick
import QtQuick.Effects
import "."

Item {
    id: s
    property var m
    width: 300
    height: 120

    RectangularShadow { anchors.fill: bg; radius: bg.radius; blur: 8; offset.y: 1; color: Theme.dark ? "#60000000" : "#14000000" }
    Rectangle {
        id: bg
        anchors.fill: parent
        anchors.margins: 2
        radius: 14
        color: Theme.card
        border.width: Theme.dark ? 0.5 : 0
        border.color: Theme.hairline

        Item {
            id: pair
            x: 16
            anchors.verticalCenter: parent.verticalCenter
            width: 96; height: 60
            Avatar { size: 58; tid: s.m.aAvatar; name: s.m.aName; x: 0 }
            Rectangle {   // white outline separating the overlap
                x: 36; width: 62; height: 62; y: -1; radius: 31
                color: Theme.card
            }
            Avatar { size: 58; tid: s.m.bAvatar; name: s.m.bName; x: 38 }
        }
        Column {
            anchors.left: pair.right
            anchors.leftMargin: 14
            anchors.right: parent.right
            anchors.rightMargin: 14
            anchors.verticalCenter: parent.verticalCenter
            spacing: 10
            Text {
                width: parent.width
                wrapMode: Text.WordWrap
                text: s.m.bNamed ? "Is this " + s.m.bName + "?" : "Same person?"
                font.family: Theme.font; font.pixelSize: 14; font.weight: Font.DemiBold
                color: Theme.text
            }
            Row {
                spacing: 8
                MacButton { text: "Yes"; kind: "primary"; small: true; onClicked: backend.confirmSame(s.m.a, s.m.b) }
                MacButton { text: "No"; small: true; onClicked: backend.notSame(s.m.a, s.m.b) }
            }
        }
    }
}
